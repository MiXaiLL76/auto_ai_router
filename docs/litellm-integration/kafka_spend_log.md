# Kafka Spend Log (SpendLog → Kafka → ClickHouse)

Auto AI Router can publish an extended copy of every spend event to Kafka, in addition to (or instead of) writing it to the LiteLLM PostgreSQL database. From Kafka the event flows into ClickHouse for analytics via a standard ClickHouse `Kafka` table engine and a materialized view — no custom consumer service is required. PostgreSQL remains the source of truth for auth (`ValidateToken`), budgets, and the LiteLLM UI; the Kafka/ClickHouse path is a separate, independently-enabled write path for analytics.

For the full design rationale (gap analysis against real LiteLLM data, config decisions, open-question resolutions), see the design document: `auto_ai_router_kafka_spend_log_tz.md` in the repository root.

## Configuration

```yaml
kafka:
  enabled: os.environ/KAFKA_ENABLED
  brokers:
    - "os.environ/KAFKA_BROKERS"      # "kafka1:9092,kafka2:9092"
  topic: "air.spend_logs"
  client_id: "auto_ai_router"

  log_queue_size: 5000
  log_batch_size: 100
  log_flush_interval: 5s

  tls_enabled: false
  sasl_mechanism: ""                   # "" | "PLAIN" | "SCRAM-SHA-256" | "SCRAM-SHA-512"
  sasl_username: "os.environ/KAFKA_SASL_USERNAME"
  sasl_password: "os.environ/KAFKA_SASL_PASSWORD"

  # Separate, independently-toggleable write-path: raw request/response
  # bodies, published to their own topic. See "Raw bodies" below for why
  # this isn't just a field on the spend event.
  raw_bodies:
    enabled: os.environ/KAFKA_RAW_BODIES_ENABLED   # default: false
    topic: "raw-bodies"
    store_raw_body: os.environ/KAFKA_RAW_BODIES_STORE_RAW_BODY       # default: false
    store_only_errors: os.environ/KAFKA_RAW_BODIES_STORE_ONLY_ERRORS # default: true
    redact_sensitive_fields: os.environ/KAFKA_RAW_BODIES_REDACT_SENSITIVE_FIELDS # default: true

  # Separate, independently-toggleable write-path: what the router
  # ANSWERED to the client. See "Router responses" below.
  router_responses:
    enabled: os.environ/KAFKA_ROUTER_RESPONSES_ENABLED   # default: false
    topic: "router-responses"
    redact_sensitive_fields: os.environ/KAFKA_ROUTER_RESPONSES_REDACT_SENSITIVE_FIELDS # default: true

litellm_db:
  enabled: true
  database_url: "os.environ/LITELLM_DATABASE_URL"
  disable_spend_logs_write: os.environ/DISABLE_PG_SPEND_LOGS   # default: false
```

| Environment variable    | Purpose                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `KAFKA_ENABLED`         | Enables the `kafka:` config section / event publishing                                                                  |
| `KAFKA_BROKERS`         | Comma-separated list of Kafka bootstrap brokers                                                                         |
| `DISABLE_PG_SPEND_LOGS` | If `true`, stops spend log writes to Postgres (`litellm_db.disable_spend_logs_write`); auth/keys/budgets are unaffected |

`kafka.enabled` and `litellm_db.disable_spend_logs_write` are independent flags:

| `kafka.enabled` | `disable_spend_logs_write` | Behavior                                                               |
| --------------- | -------------------------- | ---------------------------------------------------------------------- |
| false           | false                      | Postgres only (current default behavior)                               |
| true            | false                      | Dual-write: Postgres + Kafka                                           |
| true            | true                       | Kafka only; Postgres receives auth traffic only                        |
| false           | true                       | Invalid — rejected at config validation (spend would be lost entirely) |

Kafka availability is not treated as critical for production traffic: there is no `is_required`-style flag, and an unreachable Kafka cluster does not block startup or request handling. Producer health is reflected via the manager's `IsHealthy()` state (surfaced in health/metrics), while the manager retries delivery in the background.

## Event schema

The event is a flat JSON document, but for `attempts` (a list of objects), published to the `air.spend_logs` topic keyed by `request_id`. It builds on the existing `SpendLogEntry` used for Postgres, but expands the single `Metadata` JSON blob into typed, flat fields and adds credential/server/timing information that Postgres currently discards.

| Field                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Type                | Description                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `request_id`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | string              | Provider response id when one was captured (`chatcmpl-…`, `msg_…`), otherwise AIR's request id; two calls can share it. Also the Kafka message key                                                   |
| `air_event_id`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | string              | Minted by AIR for every call, never taken from the client; the same on every resend of the event. Deduplication key (see [Deduplication](#deduplication))                                            |
| `trace_id`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | string, omitted     | OpenTelemetry trace id of the request's spans: the way from a spend row to its trace and log records. Not `request_id`. Omitted when tracing is off                                                  |
| `start_time` / `end_time`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | timestamp           | Request start/end                                                                                                                                                                                    |
| `completion_start_time`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | timestamp, nullable | TTFT — time of first streamed token, null if not streaming                                                                                                                                           |
| `duration_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | uint                | `end_time - start_time` in milliseconds                                                                                                                                                              |
| `ttft_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | uint, nullable      | `completion_start_time - start_time` in milliseconds                                                                                                                                                 |
| `retry_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | uint, nullable      | First upstream send to the serving attempt's send, in milliseconds: what the attempts before it cost, 0 when it was the first. Omitted when the request never reached a provider                     |
| `conn_wait_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | uint, nullable      | The serving attempt asking for a connection to having one: a wait for a pooled one, or the dial, the proxy's `CONNECT` and the TLS handshake of a new one. Omitted when it got none                  |
| `conn_reused`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | bool, nullable      | Whether the serving attempt was sent on a pooled connection. `false` is a request that had one opened: `conn_wait_ms` is then what that cost it. Omitted when it got none                            |
| `ttfb_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | uint, nullable      | The serving attempt's request written to the first byte of the response: the provider's queue, before any token (`ttft_ms` includes it). Omitted when no byte came                                   |
| `upstream_attempts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | uint                | Times the request was sent upstream: 1, plus the retries and fallbacks; 0 when it never reached a provider. The attempts are in `attempts`, and are spans of the request's trace                     |
| `exit`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | string, omitted     | Exit the serving credential's attempt left through: the name its proxy gave itself in the `Via` of its reply to `CONNECT`. Omitted without a proxy, or when it names nothing                         |
| `exit_rtt_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | uint, nullable      | Round trip to that exit, measured when the serving attempt's connection was opened: the `CONNECT` written to its reply, less `exit_connect_ms`. Omitted without a proxy that gives its time          |
| `exit_connect_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | uint, nullable      | The exit's connect to the provider when that connection was opened, as its reply to `CONNECT` says it (`Server-Timing: connect;dur=<ms>`). Omitted without a proxy that gives its time               |
| `attempts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | array, omitted      | Every upstream attempt of the request, in the order sent: see [Attempts](#attempts). Omitted when the request never reached a provider                                                               |
| `call_type`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | string              | API endpoint, e.g. `/v1/chat/completions`                                                                                                                                                            |
| `api_base`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | string              | Upstream base URL the request was actually sent to                                                                                                                                                   |
| `status` / `http_status` / `error_message` / `error_class`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | string/int          | Outcome of the request                                                                                                                                                                               |
| `model` / `real_model` / `model_id` / `model_group`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | string              | Requested alias, resolved model, credential-qualified id, model group                                                                                                                                |
| `credential_name` / `credential_type` / `credential_base_url` / `credential_is_proxy_request` / `credential_actual_credential_name`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | string/bool         | Which credential served the request                                                                                                                                                                  |
| `server_router_id` / `server_version` / `server_commit` / `service_name`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | string              | Which AIR process (`server_router_id`, the hostname unless `router_id` is set), build and deployment (`service_name`, `otel.service_name`) handled the request                                       |
| `prompt_tokens`, `completion_tokens`, `total_tokens`, `audio_input_tokens`, `audio_output_tokens`, `cached_input_tokens`, `cached_audio_input_tokens`, `cache_creation_tokens`, `cache_creation_5m_tokens`, `cache_creation_1h_tokens`, `cache_creation_12h_tokens`, `cached_output_tokens`, `reasoning_tokens`, `accepted_prediction_tokens`, `rejected_prediction_tokens`, `image_count`, `image_tokens`, `video_input_tokens`, `output_image_tokens`, `web_search_requests`, `web_search_context_size`, `x_search_calls`, `x_search_posts`, `x_search_profiles`, `code_execution_calls`, `attachment_search_calls`, `collections_search_calls`, `mcp_calls`, `image_tool_generations`, `image_tool_edits` | uint/string         | Token and tool usage breakdown (`cache_creation_12h_tokens`: OpenAI's `prompt_cache_retention:"12h"` write tier, priced apart from the 30m/5m and 1h writes)                                         |
| `cache_type`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | string, nullable    | Cache mode marker: `"ephemeral"` for Alibaba/Qwen explicit cache, omitted otherwise                                                                                                                  |
| `input_cost`, `output_cost`, `audio_input_cost`, `audio_output_cost`, `reasoning_cost`, `cached_input_cost`, `explicit_cache_read_cost`, `cache_creation_cost`, `cached_output_cost`, `prediction_cost`, `image_cost`, `video_input_cost`, `web_search_cost`, `x_search_cost`, `code_execution_cost`, `attachment_search_cost`, `collections_search_cost`, `image_tool_cost`, `total_cost`                                                                                                                                                                                                                                                                                                                   | float               | Cost breakdown matching the token/tool fields above; components sum to `total_cost`. For explicit-cache requests the cache-read cost is in `explicit_cache_read_cost` and `cached_input_cost` is `0` |
| `tool_usage_cost`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | float               | Subtotal of `web_search_cost` and the other tool costs above, already contained in `total_cost` (not a separate component)                                                                           |
| `provider_reported_cost`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | float, nullable     | The provider's own cost of the request (xAI `cost_in_usd_ticks`, aggregators' `usage.cost`) for reconciliation; not part of `total_cost`, omitted when the provider reports none                     |
| `api_key_hash`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | string              | SHA-256 of the API key, same hashing as Postgres                                                                                                                                                     |
| `user_id` / `team_id` / `organization_id` / `end_user` / `key_alias` / `user_alias` / `team_alias` / `organization_alias`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | string              | Identity/attribution fields                                                                                                                                                                          |
| `requester_ip` / `session_id` / `overhead_ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | string/float        | Request origin and router overhead                                                                                                                                                                   |
| `user_agent`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | string              | The `User-Agent` of the request the router received, first 256 characters; `""` when absent and on Yandex search events; not in the reference ClickHouse DDL                                         |
| `body_captured` / `body_request_bytes` / `body_response_bytes`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | bool/uint           | **Placeholder fields — see "Out of scope" below**                                                                                                                                                    |

| `finish_reason` / `provider_stop_reason` / `stop_category` / `outcome` / `guardrail_action` | string | What ended the answer. `finish_reason` is what the client got (`stop`, `length`, `tool_calls`, `content_filter`); `provider_stop_reason` is what the provider said, untranslated (Gemini's `SAFETY`, `PROHIBITED_CONTENT`, `IMAGE_SAFETY` all become one `content_filter` for the client); `stop_category` is the category behind a refusal (Anthropic's `stop_details.category`, a Gemini `finishReason`, Azure's filtered `content_filter_results`); `guardrail_action` is Bedrock's `amazon-bedrock-guardrailAction` (`INTERVENED`/`NONE`), the only trace of a guardrail block, since Bedrock answers one with an ordinary `end_turn`; `outcome` is the single-word verdict (`stop`, `max_tokens`, `tool_calls`, `refusal`, `content_filter`, `guardrail`, `error`, `other`). No provider explanation text is ever recorded. The string fields are **omitted when empty**: an absent `finish_reason`/`provider_stop_reason`/`stop_category` means the answer never reached a terminal event; an absent `guardrail_action` means no guardrail assessed the request. `outcome` is always present. |
| `error_code` | string | The classifier's own code for a failed request (`content_policy_violation`, `invalid_image`, `invalid_image_size`, `too_many_images`, `image_too_large`, ...). `error_class` is a function of the HTTP status alone, so a policy refusal and an ordinary bad request are both `BadRequestError` there. **Omitted on a successful request** and when no code could be classified. |
| `input_image_count` / `input_document_count` / `input_image_bytes` / `input_image_formats` / `input_image_url_count` | uint/array | The media the CLIENT's request carried: parts of the conversation, not images the model was asked to generate (`image_count`). Bytes are the decoded size of the inline images; an image given by URL is counted, not fetched. |
| `input_image_sha256` | array | sha256 of each inline image's decoded bytes, in request order, calculated in the background after the request is sent (the event waits for it if it is still running). Images themselves are not stored, so this is the only way to correlate two requests carrying the same picture; an image by URL is never hashed. The key is **omitted when the request carried no inline images**; a present array is never empty. |
| `output_chars` / `usage_source` | uint/string | The answer's length in characters (from the same accumulator that estimates completion tokens) and where the billed usage came from (`provider`, `estimated`, `missing`). Together they tell an answer a provider billed as zero output tokens apart from a request that produced nothing. |

See section 4 of the design document for the complete field-by-field JSON example.

### Attempts

Each element of `attempts` is one upstream attempt of the request:

| Field                 | Type            | Description                                                                                                                                                                       |
| --------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `credential`          | string          | Credential the attempt was sent to                                                                                                                                                |
| `exit`                | string, omitted | Exit it left through, as `exit` above                                                                                                                                             |
| `kind`                | string          | `first`, `retry` (another attempt on the same credential -- a resend -- or the next credential after a failure) or `fallback`                                                     |
| `retry_reason`        | string, omitted | Why the router went on to another attempt after this one: `rate_limit`, `server_error`, `auth_error`, `payment_error`, `network_error` or `empty_stream`. Omitted when it did not |
| `http_status`         | uint            | Status of the provider's response, 0 without one. A 200 whose body or stream carried an error stays 200: `retry_reason` says what it was taken for                                |
| `throttle_kind`       | string, omitted | The kind of the 429 this attempt carried: `burst`, `per_minute`, `quota_allocation`, `daily_quota`, `billing_cap`, `capacity` or `unknown`. It may stand on a 200                 |
| `upstream_request_id` | string, omitted | The provider's id of the request, from its response headers                                                                                                                       |
| `error_type`          | string, omitted | Type of the error that left the attempt without a response, as its span's `error.type`                                                                                            |
| `error_message`       | string, omitted | That error's text. What a provider's error body said is not here: it is on the attempt's span (`aar.error.message`)                                                               |
| `start_time`          | timestamp       | When it was sent                                                                                                                                                                  |
| `duration_ms`         | uint            | Its send to the next attempt's, or to the request's end                                                                                                                           |
| `ttfb_ms`             | uint, nullable  | Its request written to the first byte of the response                                                                                                                             |
| `conn_reused`         | bool, nullable  | Whether it was sent on a pooled connection                                                                                                                                        |
| `is_final`            | bool            | `true` on the attempt the request ended on, the one the event's own fields describe (`credential_name`, `exit`, `ttfb_ms`): the last one sent to the serving credential           |

A resend is an attempt of its own: the loop gate's restart of a looping generation and the Gemini long-decode follow-up each get their own row, with their own status and their own `throttle_kind`. They continue the same credential, so their row carries no `retry_reason` -- the router did not go on to another credential after it -- and its `kind` is `retry`.

`throttle_kind` may stand on an attempt whose `http_status` is 200: a provider that hides a rate limit in the body of a 200 (a stream that opens with an error event) is a 429 the router read out of the body, and the attempt's own status stays the 200 the provider answered. The kind is the fact "a 429, of this kind, was classified for this attempt"; the status is what the provider answered.

## ClickHouse schema

A reference DDL — a `Kafka`-engine table reading `air.spend_logs`, a `MergeTree` table, and a `MATERIALIZED VIEW` connecting the two — is provided at `clickhouse/init/01_spend_logs.sql`. It matches the design document's section 8 schema and includes `air_event_id` (see [Deduplication](#deduplication)). The event's `attempts` go to a table of their own, `air.attempts`, a row for each attempt, through a second `Kafka`-engine table and view in the same file.

This DDL is a reference/example for local development and for DBAs setting up a production ClickHouse cluster — Auto AI Router itself does not create, own, or administer this schema. Retention (`TTL`) and Kafka topic partitioning are likewise left to whoever operates the target cluster; the router's only responsibility is producing well-formed events to the topic.

### Deduplication

Delivery is at least once, so a consumer can see an event more than once. Deduplicate on `air_event_id`, not `request_id`: a resent event keeps its `air_event_id`, while two different calls can share a `request_id`. For reports, read from `air.spend_logs_deduplicated` before aggregating costs or counting calls. For upstream attempts, use `air.attempts_deduplicated`, which keeps one row per `(air_event_id, attempt)`. Both views keep every row with an empty ID, including rows ingested before the migration. An event rebuilt from a `LiteLLM_SpendLogs` row for a resend after a `kafka_fallback` flag cannot carry the original `air_event_id`: the `air_event_id` in the row's metadata is the request id, not this value. Match such events against ClickHouse some other way.

### Upgrading an existing ClickHouse pipeline

The init DDL runs only for an empty ClickHouse data directory. Before deploying a router that publishes the cache and Web Search fields, pause AIR Kafka publishing and apply the migrations your schema is missing, in order:

01. [`clickhouse/migrations/002_cache_web_search_columns.sql`](../../clickhouse/migrations/002_cache_web_search_columns.sql) — cache and Web Search fields;
02. [`clickhouse/migrations/003_upstream_send_ms.sql`](../../clickhouse/migrations/003_upstream_send_ms.sql) — `upstream_send_ms`;
03. [`clickhouse/migrations/004_explicit_cache_columns.sql`](../../clickhouse/migrations/004_explicit_cache_columns.sql) — `cache_type` and `explicit_cache_read_cost` (Alibaba/Qwen explicit cache). Without it ClickHouse silently drops both keys, and explicit-cache requests show a cost breakdown that does not add up to `total_cost`.
04. [`clickhouse/migrations/005_tool_usage_columns.sql`](../../clickhouse/migrations/005_tool_usage_columns.sql) — per-tool usage and cost of built-in server-side tools (xAI `server_side_tool_usage_details`), `tool_usage_cost` and `provider_reported_cost`. Without it ClickHouse silently drops these keys; `total_cost` stays correct.
05. [`clickhouse/migrations/006_video_input_columns.sql`](../../clickhouse/migrations/006_video_input_columns.sql) — `video_input_tokens` and `video_input_cost` (input video priced apart from images, Gemini Embedding 2). Without it ClickHouse silently drops both keys, and requests with video input show a cost breakdown that does not add up to `total_cost`.
06. [`clickhouse/migrations/007_service_organization_columns.sql`](../../clickhouse/migrations/007_service_organization_columns.sql) — `service_name` (the deployment, `otel.service_name`) and `organization_alias`. Without it ClickHouse drops the two keys from every event; nothing else is affected.
07. [`clickhouse/migrations/008_cache_12h_column.sql`](../../clickhouse/migrations/008_cache_12h_column.sql) — `cache_creation_12h_tokens` (OpenAI's `prompt_cache_retention:"12h"` cache-write tier). Without it ClickHouse drops the key from every event; `total_cost` stays correct, only the per-TTL breakdown is missing.
08. [`clickhouse/migrations/009_trace_id.sql`](../../clickhouse/migrations/009_trace_id.sql) — `trace_id` (the request's OpenTelemetry trace). Without it ClickHouse drops the key from every event; nothing else changes.
09. [`clickhouse/migrations/010_upstream_path.sql`](../../clickhouse/migrations/010_upstream_path.sql) — `retry_ms`, `conn_wait_ms`, `ttfb_ms` (how the time after `upstream_send_ms` divided), `conn_reused` (whether the request had its connection opened), `upstream_attempts` and `exit` (how many times the request was sent upstream, and the exit it left through), `exit_rtt_ms` and `exit_connect_ms` (the two legs of the way through that exit). Without it ClickHouse drops the eight keys from every event; nothing else changes.
10. [`clickhouse/migrations/011_attempts.sql`](../../clickhouse/migrations/011_attempts.sql) — `air.attempts`, a row for every upstream attempt of a request, from the event's `attempts`. It adds a Kafka table and a view of its own and leaves `air.spend_logs_kafka` as it is. Without it ClickHouse drops the key from every event; nothing else changes.
11. [`clickhouse/migrations/012_air_event_id.sql`](../../clickhouse/migrations/012_air_event_id.sql) — stores `air_event_id` for spend and attempt rows and adds the deduplicated read views. Apply it before deploying AIR with the new field. With the reference Kafka settings, the old schema continues ingesting but drops the ID. Applying the migration later only captures IDs from messages consumed after the schema upgrade.
12. [`clickhouse/migrations/013_throttle_kind.sql`](../../clickhouse/migrations/013_throttle_kind.sql) — `throttle_kind` on the attempt rows: what a 429 was about (`burst`, `per_minute`, `quota_allocation`, `daily_quota`, `billing_cap`, `capacity`, `unknown`). The attempt's row keeps the provider's status, not its free text, so without this column the history says "429" and a per-minute window, a daily quota and an exhausted budget — three opposite reactions — look the same. The column is the kind of the 429 the attempt carried, so it may stand on an attempt whose `http_status` is 200 (a provider that hides a rate limit in the body of a 200). It adds a column and rebuilds the attempts view; the Kafka table is left as it is (it reads the attempts as text and the view parses them). The view's tuple reads the list by name, so a router that already writes the kind loses no attempt, and a router that does not write it yet leaves the column empty.

Every migration is safe to re-run on its own — but only forward, never out of order. Each one rebuilds `air.spend_logs_kafka` from *its own* column set alone, so re-running an earlier migration after a later one has already been applied narrows the Kafka table back down, below what the later migration added. `air.spend_logs` (the `MergeTree` table) only ever gets `ADD COLUMN`, so it keeps every column regardless — the two tables then disagree on column count, and every message the Kafka table hands to the materialized view fails with `NUMBER_OF_COLUMNS_DOESNT_MATCH` until the later migration(s) are re-applied to rebuild it with the full set again.

The `Kafka`-engine table doesn't support `ALTER ... ADD COLUMN` (ClickHouse rejects it with `NOT_IMPLEMENTED`), so each migration drops and recreates `air.spend_logs_kafka` and the materialized view with the new columns already in place, while adding the fields to the `MergeTree` table (`air.spend_logs`) with a plain `ALTER ... ADD COLUMN IF NOT EXISTS` instead — that table is never dropped. No events are lost: Kafka tracks consumer progress under `kafka_group_name`, which each migration keeps unchanged, so the recreated table resumes exactly where the old one stopped. For replicated production tables, add the cluster-specific `ON CLUSTER` clause required by your deployment.

After re-enabling publishing, send one synthetic event with non-zero `cached_audio_input_tokens`, `cache_creation_5m_tokens`, `cache_creation_1h_tokens`, `web_search_requests`, and `web_search_cost`. Verify that the row appears in `air.spend_logs` and that `system.kafka_consumers` reports no parse exceptions before completing the rollout.

PostgreSQL intentionally retains the upstream LiteLLM schema. Detailed cache and Web Search values live in `LiteLLM_SpendLogs.metadata`; the typed fields are available in Kafka and ClickHouse.

**Replication:** the `air.spend_logs` table uses plain `MergeTree` because `docker-compose.kafka.yml` runs a single, unreplicated ClickHouse node. For a production cluster with more than one replica, swap it for `ReplicatedMergeTree` (or a `Replicated` database engine) once Keeper/ZooKeeper and `{shard}`/`{replica}` macros are set up — otherwise a node failure loses spend/billing data. See the comment above the `CREATE TABLE air.spend_logs` statement in `clickhouse/init/01_spend_logs.sql` for the exact engine syntax.

## Running locally

A self-contained Kafka (KRaft, single node) + ClickHouse stack for local development is provided in `docker-compose.kafka.yml` at the repository root. It auto-applies the ClickHouse schema above on first start via the standard `docker-entrypoint-initdb.d` mechanism.

```bash
docker compose -f docker-compose.kafka.yml up -d
```

This exposes Kafka on `localhost:9092` and ClickHouse on `localhost:8123` (HTTP) / `localhost:9000` (native). Point `KAFKA_BROKERS=localhost:9092` (from the host) or `kafka:9092`/`kafka:29092` (from another container on the same compose network) at it to test the pipeline end to end.

## Out of scope: request/response bodies in the spend log

Request/response bodies do NOT go into the spend event (`air.spend_logs`). It is both heavier and much longer-retained than they need to be, and "what did every request cost" is a different question from "what did this request get" (see "Raw bodies" below for the failure case and "Router responses" below for the success case — each on its own topic, with its own retention).

The event fields `body_captured`, `body_request_bytes`, and `body_response_bytes` remain reserved placeholders: `body_captured: false`, byte counts `0`, no delivery/storage/PII-handling logic behind them.

## Raw bodies (separate write-path)

Failure-body diagnostics are published separately from the spend event, to their own Kafka topic (`kafka.raw_bodies`, default topic `raw-bodies`, staged in ClickHouse as `air.raw_bodies_kafka`/`air.raw_bodies_read`) as a flat `kafkalog.RawBodyEvent`.

The three bodies in the event are treated differently on purpose:

- **`response_body` — the provider's own error text — is published verbatim** (up to 16 KiB). It is the provider talking about the provider's own failure, and it is the only thing that says *why* a request failed: "usage limit reached", "content policy violation", "context length exceeded", "invalid model". Reducing it to a byte count makes the topic useless for its stated purpose. The one exception is a provider whose error text echoes the caller's own credential back — **CometAPI and ProMan** — whose `response_body` is replaced with `[REDACTED body bytes=N]` so the credential does not ride along with it (same rule as the router's own error log, see [Security](../advanced/security.md)).
- **`client_response_body` — what the client actually received — is published verbatim too.** The router already masked this body before writing it to the client (`maskedUpstreamErrorBody` → `classifiedBadRequestError` → `upstreamerror.ClassifyBadRequest`), so what lands here is a classified message from a fixed list ("Invalid tool_choice", "Invalid request", "The prompt was blocked by the provider's content policy"), a `code` and a `param` — never the provider's free text. Publishing it verbatim therefore adds the client's own view of the failure without adding provider internals: the two fields together answer "what did the provider say, and what did the client get instead?". The CometAPI/ProMan exception applies here too — on a mid-stream failure the client-facing body *is* the provider's raw bytes (the router had already relayed them before it could mask them), so publishing it verbatim would publish the credential with them.
- **`request_body` — the client's own request — stays redacted** (prompt content stripped, see below) and is only captured at all when `kafka.raw_bodies.store_raw_body: true`. This is the one body that carries the client's own content.

| Field                  | Type              | Description                                                                                                                                                                                                                               |
| ---------------------- | ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `request_id`           | string            | Same value as the matching `SpendEvent.request_id` / `air.errors.request_id`; also the Kafka message key                                                                                                                                  |
| `server_router_id`     | string            | Same value as the matching spend event. Join on `(request_id, server_router_id)`, not `request_id` alone — see below                                                                                                                      |
| `start_time`           | timestamp         | Same value as the matching `SpendEvent.start_time` — when this router started processing the request                                                                                                                                      |
| `end_time`             | timestamp         | Same value as the matching `SpendEvent.end_time` — when this router finished processing it; for a failure row, effectively when the error was finalized/detected                                                                          |
| `http_status`          | int               | HTTP status of the request. Usually ≥400 on a failure row, but **not always** — a mid-stream SSE error (provider returns HTTP 200, then sends an error event inside the stream) is a genuine failure with a 2xx `http_status`             |
| `error_class`          | string, omitempty | Same classification as `SpendEvent.error_class`, gated on the same canonical success/failure outcome (not on `http_status` directly, for the 2xx-mid-stream-failure reason above). Empty on success rows (see `store_only_errors` below)  |
| `response_body`        | string, omitempty | The provider's own upstream error text, verbatim (up to 16 KiB). Redacted marker and captured byte count instead, for CometAPI/ProMan credentials (their error text echoes the caller's credential)                                       |
| `client_response_body` | string, omitempty | What the client actually received, verbatim — the router's own already-masked error body. Redacted marker and captured byte count instead, for CometAPI/ProMan credentials (on a mid-stream failure this body is the provider's raw text) |
| `request_body`         | string, omitempty | The client's own request body, **with prompt/message content redacted** (see below). Only populated when `kafka.raw_bodies.store_raw_body: true`                                                                                          |

**The two response fields describe different stages.** `response_body` describes the upstream error and `client_response_body` describes the error sent to the client. Both are published verbatim, and client-facing masking is what makes those texts different — the logging never changes the response delivered to the client.

**`request_body` is a separate, explicit opt-in — off by default — and even then never carries prompt content by default.** `kafka.raw_bodies.store_raw_body` (default `false`) must be turned on deliberately for `request_body` to ever be non-empty; leaving it off (the default) preserves the original failure-response-only design exactly. When it is on, `redactRequestBodyForLogging` (`internal/proxy/proxy_helpers.go`) still strips the actual conversation content before it ever reaches `logCtx`: `messages`, `system`, `prompt`, `input`, `contents`, and `instructions` are replaced with a shape-preserving placeholder (turn count and `role` kept, `content` replaced with `"[REDACTED]"`). Every other field keeps its structure — object keys stay as they are — but every string, number and boolean in it is masked to `"[REDACTED]"` unless its key is on a short allowlist: structural and enumerated strings (`model`, `type`, `format`, `required`, `tool_choice`, `reasoning_effort`, `service_tier`, `size`, …; see `loggableStringFields`), sampling/length limits and JSON-Schema constraints (`temperature`, `top_p`, `max_tokens`, `minimum`, `maxLength`, …; see `loggableNumberFields`) and request flags (`stream`, `strict`, …; see `loggableBoolFields`). The allowlists apply only at the top level, inside known parameter objects (`reasoning`, `thinking`, `generationConfig`, …) and inside tool, function, MCP server and structured-output definitions, which also keep `name` and `server_label`. Inside any other object — `extra_body`, the client's own data — every value is masked, so `{"customer": {"name": "…", "phone": 79161234567}}` keeps only its keys. So tool and `response_format`/`text.format` schema descriptions, `enum`/`default` values, `user`, `seed`, `safety_identifier`, `prompt_cache_key`, `prediction`, a FIM `suffix`, web search `user_location` and MCP server URLs/tokens never reach the log, while model, tool names, parameter names and types do. `metadata`, `headers`, `user_location`, `latLng`, `logit_bias` and JSON-Schema literals carry client-chosen keys as well as values, so only their size is kept: an object becomes `"[REDACTED: N keys]"`, an array keeps its length. If the body isn't valid JSON (multipart, binary, malformed), nothing is captured at all rather than risk shipping something unredacted.

`kafka.raw_bodies.redact_sensitive_fields` (default `true`) governs the **client's own request body**: it is what strips the prompt content before publishing. Setting it to `false` captures the request verbatim, prompt included. This explicit debugging override can expose conversation content; it requires restricted readers and retention. It governs this Kafka stream only: the router's own stdout/OTel records and the optional file error log have their own rules, described in [Security](../advanced/security.md).

The two **response** bodies are **not** governed by this toggle — both are published verbatim either way: the provider's own error text in `response_body`, and the client's own view of it in `client_response_body`. The CometAPI/ProMan credential-echo exception applies to both, regardless of the toggle's value.

Three independent toggles control scope, all under `kafka.raw_bodies`:

| Toggle                    | Default | Effect when changed                                                                                                                                                                                                                                                 |
| ------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `store_raw_body`          | `false` | `true` additionally captures the client's request body into `request_body`                                                                                                                                                                                          |
| `store_only_errors`       | `true`  | `false` publishes an event for *every* request, not just failures — `error_class`/`response_body`/`client_response_body` stay empty on success rows; mainly useful once `store_raw_body` is also on and the goal is capturing requests generally, not just failures |
| `redact_sensitive_fields` | `true`  | `false` disables the request redaction when `store_raw_body` is on, so the prompt content is captured verbatim                                                                                                                                                      |

With all three at their defaults, only failures are published, both response bodies are published verbatim, and the client's own request body is absent (or redacted, when `store_raw_body` is on). Status, classification, identifiers and timing remain available.

This is deliberately **not** a field on `SpendEvent`/`air.spend_logs`:

- Spend/billing rows are kept for a long time (retention measured in months/years) and are meant to stay light; raw bodies are bulky and only useful for a short debugging window, so they need their own, independently configurable ClickHouse retention (`TTL`) — a separate table gives you that for free, a shared one doesn't.
- It's independently toggleable (`kafka.raw_bodies.enabled`) precisely so it can be turned on temporarily while debugging without touching the always-on spend-log path, and turned back off (or left permanently off, the default) without affecting spend/billing at all.
- By default it only fires for failures (`status == "failure"`) — no additional exposure of completion content for successful traffic beyond what already exists today, unless `store_only_errors` is explicitly disabled or a scoped capture window is active.

**Join back to the spend event / `air.errors` on `(request_id, server_router_id)`, not `request_id` alone.** In a chained deployment (one AIR instance proxying to another as an upstream credential), `request_id` is derived from the upstream provider's own response id and is echoed back through every hop unchanged — two different hops logging the same logical request in the same millisecond can share a `request_id`. `server_router_id` (the hostname/pod of the specific instance that logged the row) disambiguates them; see the `ORDER BY` on `air.logs` in your ClickHouse schema for the same reasoning applied to the spend table.

### Temporary full request capture for a key, user, team or organization

Enable `kafka.enabled`, `kafka.raw_bodies.enabled`, `store_raw_body` and
`kafka.raw_bodies.allow_scoped_capture` (default `false`). Keep `store_only_errors`
and `redact_sensitive_fields` true for ordinary traffic. Enable scoped capture only
where identity metadata writes and access to the raw-bodies topic and downstream
storage are restricted to authorized operators. Prompts can contain credentials
or personal data. Expiry stops new capture but does not delete stored records.

Merge this field into the authenticated key, user, team or organization's database
metadata, replacing the example timestamps with an approved RFC3339 interval.

```json
{
  "air_raw_bodies": {
    "enabled": true,
    "starts_at": "2026-12-23T12:00:00Z",
    "expires_at": "2026-12-23T12:15:00Z"
  }
}
```

- Add `"store_only_errors": true` inside `air_raw_bodies` for full requests
  on failures only, including streaming failures with HTTP 200. Successful
  requests follow the ordinary deployment policy. Omit the field for all
  outcomes. Older routers reject the extra field and skip scoped capture.
- A window lasts at most 24 hours. Start is inclusive and expiry exclusive.
  The first active window wins in key, user, team, organization order: the owner's
  own setting outranks the team's and the organization's. Inactive windows
  fall through. `{"enabled":false}` or an invalid setting blocks inherited capture.
  Invalid settings log the identity level and validation reason without metadata
  values. An explicit opt-out is silent. Startup rejects scoped capture if
  the raw-body publisher or request storage is disabled.
  Remove the field to inherit again. Manual edits follow the authentication cache
  TTL. A request already in flight uses its original window and checks expiry
  again at completion.
- Eligible successes and failures publish the unredacted request after ingress
  sanitization, before provider conversion. Client-supplied metadata cannot enable
  it. WebSocket continuations capture only the submitted turn, without restored
  history. Compact requests capture the submitted input before chat conversion.
  Existing proxy exclusions and response redaction rules still apply.
- The usual 16 KiB request cap is bypassed. Non-UTF-8 requests and events over
  990,000 encoded bytes fall back to ordinary diagnostics with a warning.
  The raw-body manager reserves up to 64 MiB total for encoded scoped events
  across the queue, active batches, retries and dead-letter queue. On exhaustion
  it falls back to ordinary diagnostics. This budget excludes temporary encoding
  buffers and in-flight HTTP requests.
  Kafka publishing remains best effort. Use the existing raw-bodies retention
  policy or a restricted deployment with shorter retention as appropriate.

### Joining raw bodies to errors

A reference join view for a ClickHouse deployment with the matching `air.errors`/`air.raw_bodies` tables:

```sql
CREATE VIEW air.errors_with_raw AS
SELECT e.*, b.response_body, b.client_response_body, b.request_body
FROM air.errors AS e
LEFT JOIN air.raw_bodies AS b
    ON e.request_id = b.request_id AND e.server_router_id = b.server_router_id;
```

## Router responses (separate write-path)

What the router **answered** to the client is published on its own topic (`kafka.router_responses`, default topic `router-responses`, staged in ClickHouse as `air.router_responses`/`air.router_responses_read`) as a flat `kafkalog.RouterResponseEvent`.

It is a separate path from both of the ones above, for two reasons. The **volume** is different — one message per request, not per failure — so its retention is sized on its own (7 days, against the spend log's months). And the **question** is different: the spend log says what a request cost, the raw bodies say why it failed, and this says what the client actually got, which is the first question a cost or a behaviour reconciliation asks.

The body is the response **after** the router's own transformations — model alias resolution, the Responses/Chat shape conversion, the cost injection — so the row shows what the client received, not what the provider said. For a streamed request the captured body is the reassembled (non-stream) shape the router produced for it; `is_streaming` records that the client had asked for a stream, so nobody reads the row as a byte-exact transcript.

| Field              | Type              | Description                                                                     |
| ------------------ | ----------------- | ------------------------------------------------------------------------------- |
| `request_id`       | string            | The request's id — joins to the spend log and to the raw-bodies row             |
| `server_router_id` | string            | Which router served it (a chained request has one row per hop)                  |
| `start_time`       | datetime          | When the request started                                                        |
| `end_time`         | datetime          | When it finished                                                                |
| `http_status`      | number            | The status the client received                                                  |
| `status`           | string            | `success` or `failure` — the same canonical value the spend log uses            |
| `error_class`      | string, omitempty | The failure's class, for a failed request (see [Error classes](#error-classes)) |
| `error_origin`     | string, omitempty | Which code path produced the failure                                            |
| `model`            | string, omitempty | The client-facing model name                                                    |
| `real_model`       | string, omitempty | The provider-side model name                                                    |
| `credential`       | string, omitempty | The credential that served it                                                   |
| `is_streaming`     | bool              | Whether the client asked for a stream                                           |
| `response_body`    | string, omitempty | The body the client received, masked (see below)                                |

### Error classes

`error_class` is derived from the status recorded in the same row, by a pure function: no response body, no attempt history, no request state. Re-deriving it from a stored `http_status` therefore always returns the value that was stored, and every sink describing one request (the Postgres row and all three Kafka topics) carries the same class, computed once.

| status        | `error_class`              |
| ------------- | -------------------------- |
| 400           | `BadRequestError`          |
| 401           | `AuthenticationError`      |
| 402           | `InsufficientQuotaError`   |
| 403           | `PermissionDeniedError`    |
| 404           | `NotFoundError`            |
| 408, 504      | `Timeout`                  |
| 422           | `UnprocessableEntityError` |
| 429           | `RateLimitError`           |
| 499           | `ClientDisconnected`       |
| 500, 501      | `InternalServerError`      |
| 502, 505      | `APIConnectionError`       |
| 503, 507, 529 | `ServiceUnavailableError`  |
| other 4xx     | `BadRequestError`          |
| other 5xx     | `APIConnectionError`       |

408 and 504 share a class deliberately: they are the same failure seen from the two ends of the connection, and a chained request must not classify it differently depending on which router observed it. 504 previously shared `APIConnectionError` with 502, which made a timeout indistinguishable from a broken connection in analytics.

The class always describes the request's final outcome, which is the status the client received — not an earlier retry attempt. To see the individual attempts, use the `air.attempts` table rather than trying to recover them from `error_class`.

### Redaction

`kafka.router_responses.redact_sensitive_fields` (default `true`) masks the model's **own text** while keeping the response's **structure**: the content fields become `[REDACTED]`, while the model, the usage, the ids, the finish reasons and the tool calls' shape survive.

```json
{
  "choices": [{"finish_reason": "stop", "index": 0, "message": {"content": "[REDACTED]", "role": "assistant"}}],
  "created": 1794422795,
  "id": "chatcmpl-msg_0140m0Ta3fVULjc3iSmSEOiN",
  "model": "anthropic/claude-opus-4.8",
  "object": "chat.completion",
  "usage": {"completion_tokens": 1, "prompt_tokens": 75410, "total_tokens": 75411}
}
```

That is the point of the feature: with the text gone, the row still says which model answered, how many tokens it used and how it ended — which is what an error analysis or a cost reconciliation needs. The redaction covers the model's answer, its reasoning, a tool call's arguments and a refusal; it does not cover the request's own fields, which live in the raw-bodies stream.

The redaction is *selective*, unlike the raw-bodies redaction, which replaces the whole body with a `[REDACTED body bytes=N]` placeholder. That placeholder is right for a provider's error text, whose only value is in its message, and wrong for a response: the whole point of capturing it is its shape, and a placeholder for the whole body leaves nothing to read. A body that is not valid JSON fails closed — it is published as a placeholder rather than as the original text, since an unparseable body might be a plain-text answer.

Setting `redact_sensitive_fields: false` publishes the bodies verbatim. That is a deliberate, explicit escape hatch for a short-lived, access-controlled debugging session: it ships the model's output — the customer's data — off-box. It requires restricted readers and retention.

### Scope

`kafka.router_responses.enabled` (default `false`) turns the whole path on. It is independently toggleable so it can be turned on for a debugging window without touching the always-on spend-log path, and turned back off without affecting spend/billing at all.

Two things it deliberately does NOT depend on:

- **The spend log.** The response is published *before* the cost is resolved. The cost resolution fails closed when a model's price is missing (the spend row is dropped), and a router that cannot price a model must still be able to say what that model answered.
- **The request being billable.** A failed request's body is captured too — the client got a body, and that body is what an operator needs to see.

The proxy/chain-audit traffic is excluded, exactly as it is for the raw bodies.

### Moderation observations

When `moderation.enabled` is on, each checked request carries one observation on
its events, in **both** `observe` and `enforce` mode (the configuration guide
requires `kafka.enabled` for moderation, so the record always has a destination).
It includes `air_event_id` for correlation and deduplication, the organization
and `request_path`, and the verdict:

| Field                                               | Meaning                                                                                                                                                                 |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `moderation_mode`                                   | `observe` or `enforce`                                                                                                                                                  |
| `moderation_model`                                  | the classifier model that produced the verdict                                                                                                                          |
| `moderation_score`                                  | the highest per-question score, 0-100                                                                                                                                   |
| `moderation_scores`                                 | every configured question's score, keyed by question                                                                                                                    |
| `moderation_threshold`                              | the score at which a question counts as a violation                                                                                                                     |
| `moderation_questions_version`                      | hash of the questions file the verdict used                                                                                                                             |
| `moderation_source`                                 | where the verdict came from                                                                                                                                             |
| `moderation_outcome`                                | `allow`, `block`, `would_block` (observe mode) or `error`                                                                                                               |
| `moderation_categories`                             | the questions that met the threshold, comma-joined                                                                                                                      |
| `moderation_error_kind`, `moderation_error_message` | set when the check failed                                                                                                                                               |
| `moderation_http_status`                            | the Decisions HTTP status, always emitted: `0` when none was obtained                                                                                                   |
| `moderation_duration_ms`                            | how long the check took                                                                                                                                                 |
| `moderation_skipped_attachments`                    | attachments the router could not read, so they were not screened; omitted when none were. Each entry names the position, type and a label (filename, `file_id` or host) |
| `would_block`                                       | the verdict, whether or not the mode enforces it                                                                                                                        |

`moderation_outcome` follows what happened to the request, not only the verdict:
`observe` mode never blocks, so a violating request records `would_block` with
`would_block: true` and is forwarded; `enforce` mode answers it with a 400 and
records `block`. A clean request records `allow` in either mode, and a request
with nothing to screen records `no_input`.

`provider_outcome` records `response`, `content_policy_refusal`, `rate_limited`,
`timeout`, `error`, `client_aborted` or `not_called`.
`provider_http_status` is the recorded upstream HTTP status when available.
`http_status` and `response_body` describe the reply sent to the client.
An observation can have an empty reply body. For observed SSE replies, the
captured prefix contains complete JSON event payloads, and native Responses
WebSocket turns capture the terminal event. Observation bodies use the
moderation-specific `capture_response_text` setting and the existing size cap.

## Implementation notes

The Kafka producer/event-builder lives in `internal/kafkalog` (manager, event, config, async logger). Both write-paths share one generic `Logger[T]` engine (`T` is a pointer type implementing `Keyed`, i.e. `*SpendEvent` or `*RawBodyEvent`) — same queue/batch/retry/DLQ/health-check machinery, just parameterized over the event type and pointed at a different topic (`Manager`/`DefaultManager` for spend events, `RawBodyManager`/`DefaultRawBodyManager` for error bodies).

Both are wired into the existing spend-logging call site in `internal/proxy/proxy_log.go` (`logSpendToLiteLLMDB`), which already runs from every place a request's log is finalized — no changes to individual call sites are needed to add either Kafka publish. The raw-body publish additionally requires `kafka.raw_bodies.enabled`, plus either `status == "failure"` or `store_only_errors: false`.
