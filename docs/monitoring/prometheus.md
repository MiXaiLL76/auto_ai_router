# Prometheus Metrics

Enable Prometheus metrics in the config:

```yaml
monitoring:
  prometheus_enabled: true
```

Metrics are available at `/metrics`.

The same metrics can also be **pushed** to an OTLP collector instead of (or in addition to) being scraped — see [OpenTelemetry](otel.md).

## Available Metrics

| Metric                                              | Type      | Description                                                   |
| --------------------------------------------------- | --------- | ------------------------------------------------------------- |
| `auto_ai_router_credential_rpm_current`             | Gauge     | Current RPM usage per credential                              |
| `auto_ai_router_credential_tpm_current`             | Gauge     | Current TPM usage per credential                              |
| `auto_ai_router_credential_banned`                  | Gauge     | Ban status per credential (1 = banned)                        |
| `auto_ai_router_requests_total`                     | Counter   | Total requests processed                                      |
| `auto_ai_router_requests_duration_seconds`          | Histogram | Request latency distribution                                  |
| `auto_ai_router_time_to_first_token_seconds`        | Histogram | Time to first token, by credential, model and endpoint        |
| `auto_ai_router_aborted_requests_total`             | Counter   | Client-aborted requests by credential, model, and endpoint    |
| `auto_ai_router_requests_shed_total`                | Counter   | API requests refused at `server.max_in_flight_requests`       |
| `auto_ai_router_loop_gate_streams_total`            | Counter   | Streams watched by the [loop gate](../advanced/loop_gate.md)  |
| `auto_ai_router_loop_gate_firings_total`            | Counter   | Looping generations seen by the loop gate, by channel         |
| `auto_ai_router_loop_gate_words_after_firing_total` | Counter   | Words generated after a loop gate firing                      |
| `auto_ai_router_loop_gate_restarts_total`           | Counter   | Looping generations the loop gate restarted (enforce)         |
| `auto_ai_router_loop_gate_recovered_total`          | Counter   | Restarted generations that finished without a cut             |
| `auto_ai_router_loop_gate_cuts_total`               | Counter   | Streams the loop gate cut short (enforce)                     |
| `auto_ai_router_spend_dropped_total`                | Counter   | Spend rows dropped before the Postgres queue, by `reason`     |
| `auto_ai_router_throttle_kind_total`                | Counter   | Provider 429 responses by throttle subtype, credential, model |

`auto_ai_router_time_to_first_token_seconds` runs from the start of the request to the first content, reasoning or tool-call delta of the stream (not its first byte). It has a sample for every request that streamed one: a client's own stream, and, with `server.force_stream_for_ttft`, a non-streamed request AIR sent upstream as a stream. `model` is the name the client asked for, so a model served by several credentials (replicas of a self-hosted model) is read as one series, next to the per-model TTFT of the model server and of the gateway in front of AIR:

```promql
histogram_quantile(0.95, sum by (le, model) (rate(auto_ai_router_time_to_first_token_seconds_bucket[5m])))
```

The `reason` of `auto_ai_router_spend_dropped_total` is `queue_full_timeout` when the queue stayed full for `litellm_db.log_queue_full_timeout`, and `queue_full_no_wait` when that timeout is `0`.

`auto_ai_router_throttle_kind_total` labels each provider 429 with the subtype AIR's classifier read from the response body: `burst`, `per_minute`, `quota_allocation`, `daily_quota`, `billing_cap`, `capacity`, or `unknown` when the body carries no recognised marker. It counts the same kind that is sent to the health worker in the account event, so an operator can see which kinds are driving a 429 storm. The kind is also added as `throttle_kind` to the `ERROR` line of a failed upstream request (`"Upstream request completed with error status"`), which is the level production keeps — a per-429 `INFO` line would be filtered out at the default `logging_level: error`.

A body the vocabulary does not cover is promoted with the provider's `Retry-After` header (delta-seconds or HTTP-date), and the health worker receives the promoted kind. A stated reset of an hour or more and up to two days is split by length, because the worker's durations are fixed per kind and it ignores `Retry-After` beside a kind's own `ban_duration`: an hour to six hours is `quota_allocation` (an hour, with a probe), six hours to two days is `daily_quota` (twelve hours, no probe). A stated window under an hour is `per_minute`.

A body that only matched the generic "rate limit" wording is refined the same way. An hourly limit (`per hour`/`hourly`) is a quota rather than a window: a header in the short bucket moves it to `quota_allocation` so a 30-second ban does not repeat the loop once an hour, but a header at or past the daily split leaves it `per_minute` — a gateway that stamps a flat twelve hours on every 429 must not turn an hourly limit into a daily quota. A body that names a kind, an explicit per-minute window, or a busy/overloaded model keeps its own verdict: the header never overrides it, and a busy model's stated wait is its expected recovery, not a quota.

The two buckets approximate a duration the worker cannot receive — there is no "ban for exactly the stated span" kind — so the worst error inside a bucket stays under the bucket's own duration. A reset stated above twelve hours still lands in `daily_quota`'s twelve, which is an under-ban: the account returns before the provider's stated reset and is banned again on the next 429.

```promql
sum by (kind) (rate(auto_ai_router_throttle_kind_total[5m]))
```

## Per-Key Metrics

Opt-in request counters per LiteLLM API key. Requires `litellm_db.enabled: true` (keys are identified through LiteLLM token validation) and `prometheus_enabled` or `otel.enabled`; otherwise the flag is ignored with a startup warning.

```yaml
monitoring:
  prometheus_enabled: true
  key_metrics:
    enabled: true
    # Owner labels on auto_ai_router_key_info. Default (unset): all but
    # user_email; [] disables owner labels (the info series keeps only `key`).
    info_labels: [key_alias, user_id, team_id, team_alias, organization_id, organization_alias]
    max_keys: 5000 # distinct keys; later keys are counted as key="__other__" (0 = unlimited)
    idle_ttl: 24h # drop series of keys without traffic this long (0 = never)
```

| Metric                              | Type    | Labels                    | Description                                 |
| ----------------------------------- | ------- | ------------------------- | ------------------------------------------- |
| `auto_ai_router_key_requests_total` | Counter | `key`, `status`           | Requests per key by the final HTTP status   |
| `auto_ai_router_key_info`           | Gauge   | `key`, `<info_labels...>` | Owner metadata per key, value is always `1` |

- `key` is the first 12 hex characters of the key's sha256 hash (find the key with `WHERE token LIKE '<key>%'`), or `master` for the router master key. The full hash is never exposed: LiteLLM auth accepts a hashed token as a bearer credential.
- `status` is the HTTP status the client received, so budget (402) and key RPM/TPM (429) rejections are counted. Requests rejected during authentication (unknown, expired or blocked key) have no key and are not counted. A streaming response that failed mid-stream after a 200 counts as 200. A client that disconnected before any status was sent (or aborted a WebSocket turn) counts as `499`, as in nginx; exclude it from error rates with `status!="499"`.
- Every authenticated API call counts, including `GET /v1/models`. Each WebSocket Responses turn counts as one request; the `101` upgrade itself is not counted.
- Owner labels are only on `auto_ai_router_key_info`; join them in PromQL on `(key, instance)`. Every replica exports its own info series for the keys it served, so joining on `key` alone fails with "many-to-many matching" as soon as there is more than one replica. With `otel.enabled` only (no `/metrics` scrape), make sure the OTLP pipeline still gives each replica a distinct `instance` label (e.g. from `service.instance.id`), or the join fails the same way. Changing a key's alias replaces its info series, so the join stays one-to-one.
- The join drops `key="__other__"` (no info series), so once `max_keys` is reached every joined panel silently undercounts. The bundled Grafana dashboards show it as the "Overflow (`__other__`)" value of the Key RPM stat; alert on `sum(rate(auto_ai_router_key_requests_total{key="__other__"}[5m])) > 0` and raise `max_keys`.

`info_labels` values: `key_alias`, `user_id`, `user_email`, `team_id`, `team_alias`, `organization_id`, `organization_alias`. `/metrics` is usually unauthenticated inside the cluster, so `user_email` is opt-in.

Example queries:

```promql
# Requests per minute per key (top 10), with alias
topk(10, sum by (key, key_alias) (
  rate(auto_ai_router_key_requests_total[5m]) * 60
  * on (key, instance) group_left (key_alias) auto_ai_router_key_info
))

# Requests per minute by team
sum by (team_alias) (
  rate(auto_ai_router_key_requests_total[5m]) * 60
  * on (key, instance) group_left (team_alias) auto_ai_router_key_info
)

# Error share per user (4xx + 5xx, client disconnects excluded)
sum by (user_id) (
  rate(auto_ai_router_key_requests_total{status=~"[45]..",status!="499"}[5m])
  * on (key, instance) group_left (user_id) auto_ai_router_key_info
)
/
sum by (user_id) (
  rate(auto_ai_router_key_requests_total[5m])
  * on (key, instance) group_left (user_id) auto_ai_router_key_info
)
```

## Proxy Credential Exclusion

Proxy credentials are **not** included in Prometheus metrics. Their statistics are available through the `/health` endpoint and are synchronized from the remote `/health` endpoint every 30 seconds.

## Scrape Configuration

Example Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: 'auto-ai-router'
    scrape_interval: 15s
    static_configs:
      - targets: ['localhost:8080']
```
