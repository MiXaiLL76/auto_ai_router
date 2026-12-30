# LiteLLM Database Integration

Auto AI Router can integrate with a LiteLLM PostgreSQL database for spend logging and API key authentication.

Provider-based team attribution is controlled by the server-level `credential_name_as_team_id` setting, independently of the database connection settings below.

## Configuration

```yaml
litellm_db:
  enabled: true
  is_required: false
  database_url: "os.environ/LITELLM_DATABASE_URL"
  max_conns: 25
  min_conns: 5
  log_queue_size: 5000
  include_team_spend_in_user_spend: true
```

## Parameters

| Parameter                          | Type     | Default | Description                                                                                                                                            |
| ---------------------------------- | -------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `enabled`                          | bool     | false   | Enable LiteLLM DB integration                                                                                                                          |
| `is_required`                      | bool     | false   | Fail startup if DB connection fails                                                                                                                    |
| `database_url`                     | string   | —       | PostgreSQL connection string (supports env variables)                                                                                                  |
| `load_db_models`                   | bool     | false   | Serve deployments from `LiteLLM_ProxyModelTable`                                                                                                       |
| `sync_config`                      | bool     | false   | Read price profiles, the model catalog, organization policies and rollout from the `air_*` rows of `LiteLLM_Config`, independently of `load_db_models` |
| `db_model_sync_interval`           | duration | 1m      | How often DB models (and, if `sync_config` is set, `air_*` config) are reloaded                                                                        |
| `max_conns`                        | int      | 25      | Maximum database connections                                                                                                                           |
| `min_conns`                        | int      | 5       | Minimum database connections                                                                                                                           |
| `health_check_interval`            | duration | 10s     | DB health check interval                                                                                                                               |
| `connect_timeout`                  | duration | 5s      | Connection timeout                                                                                                                                     |
| `auth_cache_ttl`                   | duration | 5s      | Auth cache TTL                                                                                                                                         |
| `auth_cache_size`                  | int      | 10000   | Auth cache size                                                                                                                                        |
| `log_queue_size`                   | int      | 5000    | Spend log queue size                                                                                                                                   |
| `log_batch_size`                   | int      | 100     | Spend log batch size                                                                                                                                   |
| `log_flush_interval`               | duration | 5s      | Spend log flush interval                                                                                                                               |
| `log_queue_full_timeout`           | duration | 5s      | Wait for room in a full spend queue before the row is dropped (`0`: drop at once)                                                                      |
| `log_workers`                      | int      | 4       | Parallel spend log writer workers                                                                                                                      |
| `spend_updates_single_round_trip`  | bool     | false   | Send a batch's counter, budget window and daily updates in one round trip (a pgx batch)                                                                |
| `disable_spend_logs_write`         | bool     | false   | Skip spend writes to Postgres ([Kafka](kafka_spend_log.md) as the only sink)                                                                           |
| `include_team_spend_in_user_spend` | bool     | true    | Include team-bound events in user spend (`LiteLLM_UserTable` and `LiteLLM_DailyUserSpend`); the user row takes a key its owner pays for regardless     |
| `personal_organization_id`         | string   | —       | The organization whose keys their owner's own budget pays for; any other organization pays for its keys ([below](#personal-organization))              |
| `daily_spend_timezone`             | string   | UTC     | Timezone the daily spend tables are grouped by                                                                                                         |
| `enforce_key_budget_windows`       | bool     | false   | Enforce key `budget_limits` and write window spend rows                                                                                                |
| `budget_timezone`                  | string   | UTC     | Calendar of the key budget windows (`budget_limits`)                                                                                                   |
| `budget_reset_time`                | string   | 00:00   | Time of day the day, week and month key budget windows reset at                                                                                        |
| `enable_cost_margin`               | bool     | false   | Apply `metadata.cost_margin_config` markup ([pricing](pricing.md#cost-margin))                                                                         |

### Budget window timezone

These settings apply only when `enforce_key_budget_windows: true`; the window mechanism is disabled by default.

`budget_timezone` sets where the key budget windows ([`budget_limits`](litellm_auth.md#1a-key-budget-windows-budget_limits)) start and end: with `Europe/Moscow`, a `1d` window runs from 00:00 Moscow time (21:00 UTC), a `7d` window from Monday 00:00 and a `1mo` window from the 1st of the month 00:00. `budget_reset_time` (`"HH:MM"` or `"HH:MM:SS"`) moves those day, week and month boundaries to another time of day; hour and minute windows and `24h`/`daily` keep theirs, as in LiteLLM. Around a daylight saving change a window stretches or shrinks with the clock, as the day does (23 or 25 hours); every instant still falls into exactly one window. They are LiteLLM's `litellm_settings.timezone` and `budget_reset_time` for these windows, independent of `daily_spend_timezone`. Stored timestamps stay UTC.

### Personal organization

LiteLLM adds the spend of every key to its owner's `LiteLLM_UserTable` row and checks a key without a team against that row's `max_budget`, whichever organization the key belongs to. Where the user row is a person's own prepaid balance, their usage in an organization would be charged twice. `personal_organization_id` gives every key one payer, decided by the key's organization (its own, else its team's):

| The key's organization              | Paid for and limited by                                                                 |
| ----------------------------------- | --------------------------------------------------------------------------------------- |
| `personal_organization_id`, or none | its owner's user row, team or no team                                                   |
| any other organization              | that organization alone, with its team's, its member's and the key's own limits as caps |

```yaml
litellm_db:
  personal_organization_id: "os.environ/PERSONAL_ORGANIZATION_ID" # or the id itself; ${...} is not expanded
```

A key its owner pays for:

- is checked, reserved and rate-limited at the `user` level (budget, TPM, RPM) also when it has a team;
- adds its spend to its owner's `LiteLLM_UserTable` also when it has a team: `include_team_spend_in_user_spend` does not apply to it there.

Only a key's own owner is charged as its payer. On a key without an owner, the user an identity header names (`X-AIR-User-Id` and the like) is reported in the spend log and the daily tables, and its `LiteLLM_UserTable` row is never charged.

A key its organization pays for:

- carries none of its owner's limits: no user check, and no `user` level in budget reservation, rate limits and video holds;
- does not add its spend to its owner's `LiteLLM_UserTable.spend` and `model_spend`;
- is charged to its organization also when the organization is only its team's and has no `organization_policies` entry (without the setting such a key charges no organization, as before).

The key, its team, organization, team and organization memberships, `LiteLLM_SpendLogs`, the daily tables and Kafka are written as before. `LiteLLM_DailyUserSpend` is usage, who used what, not billing: it follows `include_team_spend_in_user_spend` alone, whoever pays. An organization id with no organization row counts as none: the owner pays. The payer is decided once, when the key is loaded, from the organization row the token query already joins: no extra query, and a change follows `auth_cache_ttl`. A video job keeps the payer it was admitted with, and its reservation is refused if the key's payer has changed since.

Spend in flight when an organization is deleted is recorded in the spend log and on the key but debits nobody; the router logs a warning with the organization and the amount. LiteLLM's foreign key then leaves that organization's keys with no organization, so their owners pay from then on.

At start the router checks that `personal_organization_id` names a row of `LiteLLM_OrganizationTable` and exits if it does not, also with `is_required: false`: an id that names no organization would make every organization, the personal one included, pay for its own keys, and no personal balance would be charged or checked. An `os.environ/` reference to an unset or empty variable is a configuration error. If the database cannot be reached at start, or the check itself fails, `is_required` decides as for any start failure: `true` exits; `false` leaves the no-op manager, which refuses every virtual key until a restart.

Unset (the default), every key is charged and limited as by LiteLLM: a key with a team skips the user check, and `include_team_spend_in_user_spend` decides whether its spend reaches the user.

## Features

- **Spend logging** — records token usage, costs, and request metadata
- **Daily aggregation** — aggregates spend by user, team, organization, and end user
- **API key auth** — validates API keys against LiteLLM verification tokens
- **Batch processing** — logs are batched and flushed periodically for performance
- **Dead Letter Queue** — failed log inserts are captured for later retry

## Daily aggregation timezone

By default the `date` column of the daily spend tables holds the **UTC** calendar day of the request, the day LiteLLM itself aggregates by. `daily_spend_timezone` moves that boundary to a local day: with `Europe/Moscow`, a request at `2026-03-10T22:30:00Z` counts towards `2026-03-11`. Only that column follows the setting — every table AIR aggregates takes the day from one computed value, so they cannot disagree with each other, and stored timestamps such as `LiteLLM_SpendLogs.startTime` and `created_at`/`updated_at` stay UTC.

## Partitioned `LiteLLM_SpendLogs`

AIR supports a `LiteLLM_SpendLogs` table partitioned by `"startTime"` with the primary key
`(request_id, "startTime")`, the same way LiteLLM does. No setting is needed.

## Models from the LiteLLM database

AIR loads deployments from `LiteLLM_ProxyModelTable` and the credentials they are bound
to, so a fleet managed through the LiteLLM admin UI can be served without repeating it
in `config.yaml`. The mapping follows LiteLLM's own semantics:

- **Credential binding** — a deployment is bound through `litellm_params.litellm_credential_name`
  (stored encrypted with the master key). A credential without a provider of its own takes it
  from the deployments that use it.
- **Provider** — `hosted_vllm` and `vllm` become the [`vllm`](../providers/vllm.md) type.
  The `hosted_vllm/` prefix in `litellm_params.model` is stripped before the request reaches
  vLLM; other slashes (`Qwen/Qwen3-8B`) are part of the model id and are kept. A vLLM
  deployment with only an inline `api_base` (no API key) is accepted too.
- **Several deployments, one name** — deployments sharing a `model_name` form one pool.
- **Aliases** — `router_settings.model_group_alias` from `LiteLLM_Config` is imported as public
  model aliases. As in LiteLLM the alias is resolved to its target group before a deployment is
  picked, so both names share one set of deployments and the target's rate limits, balancer
  state and price; the alias is still listed in `/v1/models`. A key whose model list contains
  either name may use the alias. A real model group with the alias's name wins over the alias,
  and a `public_model_alias` from the config wins over the imported one.
- **Rerank** — `mode: rerank` deployments are loaded like any other and served on
  [`/v1/rerank`](../providers/vllm.md#rerank).
- **Skipped** — deployments with `blocked = true`.
- **Not imported** — `router_settings.fallbacks`. AIR fails over between credentials of one
  model, not between models, so `coder-ultra -> qwen-ultra` style rules are ignored.
- **Default parameters** — see [vLLM](../providers/vllm.md#default-parameters).
- **Vision support** — `model_info.supports_vision` becomes the model's `supports_vision`
  flag (a `false` from either `config.yaml` or the database wins). See [Vision Fallback](../advanced/vision_fallback.md).

## Identifying the user

LiteLLM's `user_header_mappings` is replaced by fixed headers. The `-Email` headers set the
**end user** (`LiteLLM_EndUserTable`, `LiteLLM_DailyEndUserSpend`); the `-Id` headers set the
**user** recorded in the spend log and `LiteLLM_DailyUserSpend`. The `-Id` headers apply only to
service keys that have no owner (`user_id` is empty); on a key that has an owner they are
ignored and the owner is recorded. The first header present (in this order) wins; empty, longer than 256 bytes, or non-printable
values are ignored.

| Purpose  | Headers, highest priority first                                                    |
| -------- | ---------------------------------------------------------------------------------- |
| End user | `X-AIR-User-Email`, `X-End-User`, `X-OpenWebUI-User-Email`, `X-AirClaw-User-Email` |
| User id  | `X-AIR-User-Id`, `X-OpenWebUI-User-Id`, `X-AirClaw-User-Id`                        |

There is no fallback to the request body (`user`, `metadata.user_id`) and the key owner's
email is never used as an end user. The headers affect statistics only: authentication and
budget checks keep using the key's own user. They are taken on trust, so expose service keys
only to clients that set them honestly (typically behind OpenWebUI or another gateway).

Spend rows also keep the `User-Agent` of the request the router received in `metadata.user_agent`,
cut to 256 characters (`""` when there is none), as LiteLLM does. Yandex search and video rows do
not carry it. The value is client-supplied text and may hold personal data.

## Model names in spend records

As in LiteLLM, `model` holds the deployment's provider-facing name and `model_group` the name
the client asked for. A request for the alias `qwen-ultra` served by `qwen397b-int4` is
recorded as `model = qwen397b-int4`, `model_group = qwen-ultra`; both keys of the daily tables
are filled accordingly. For a failed request that never reached a deployment, `model` falls
back to the requested name.

## Database URL

The connection string follows the standard PostgreSQL format:

```
postgresql://user:password@host:5432/litellm
```

Use environment variables for security:

```yaml
litellm_db:
  database_url: "os.environ/LITELLM_DATABASE_URL"
```

```bash
export LITELLM_DATABASE_URL="postgresql://user:password@localhost:5432/litellm"
```

## The catalog's own fields in a LiteLLM row (`air_*`)

The account catalog (llm-router-org/account-service) keeps the routers' credentials here instead of a database
of its own: a credential is a `LiteLLM_CredentialsTable` row, and each model it serves is a `LiteLLM_ProxyModelTable`
deployment. LiteLLM has no column for most of what an AIR route carries, so those fields travel in the two tables'
`jsonb` columns under `air_*` keys. The loader reads them; a field absent from the JSON means "inherit the router's
default", exactly as an omitted key in `config.yaml`.

**`credential_values`** - the key and endpoint, as LiteLLM stores them. `api_key` may be a reference,
`os.environ/VAR_NAME`: the catalog keeps keys in Vault and names them, so the loader resolves the reference with the
same rule `config.yaml` uses. Values that are real keys are encrypted by LiteLLM with the master key as usual.

**`credential_info`** - the credential's own fields:

| Key                                                                                                                                                    | Meaning                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `air_auth_type`                                                                                                                                        | `bearer` or `x-api-key` (Anthropic-family providers)                                                              |
| `air_routing_id`                                                                                                                                       | scope-visibility id, `route-<digits>`                                                                             |
| `air_priority`, `air_fallback_priority`, `air_weight`, `air_is_fallback`                                                                               | the balancer's ordering                                                                                           |
| `air_rpm`, `air_tpm`                                                                                                                                   | the credential's limits (absent = unlimited)                                                                      |
| `air_inline_image_urls`                                                                                                                                | Set to true for OpenAI endpoints requiring inline images, such as Bedrock.                                        |
| `air_image_edits_via_generations`                                                                                                                      | Set to true for OpenAI-compatible endpoints that edit images on `/images/generations`.                            |
| `air_system_one`, `air_deepseek_tools`, `air_moonshot_tools`, `air_google_proto`, `air_openai_proto`                                                   | protocol switches                                                                                                 |
| `air_request_headers`                                                                                                                                  | fixed upstream headers, `{name: value}`                                                                           |
| `air_proxy_url`                                                                                                                                        | the egress exit; absent = straight from the cluster                                                               |
| `air_credentials_file`                                                                                                                                 | a Vertex service account's path, as `config.yaml`'s `credentials_file`; wins over the inline `vertex_credentials` |
| `air_response_header_timeout`, `air_first_token_timeout`, `air_commit_deadline`, `air_attempt_reserve`, `air_drain_timeout`, `air_attempt_timeout_ban` | budgets, `"15s"` or seconds                                                                                       |
| `air_drain_upstream_on_abort`                                                                                                                          | bool, an explicit false is kept (it is not "inherit")                                                             |
| `air_active`, `air_disabled_reason`, `air_disabled_until`, `air_note`, `air_position`                                                                  | the catalog's metadata, so the panel's view survives                                                              |

**`litellm_params`** - the model's own fields, beside LiteLLM's `model`, `rpm`, `tpm` and `credential_name`:

| Key                                                                                                                                                                                             | Meaning                                                        |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `air_weight`                                                                                                                                                                                    | the model's balance weight                                     |
| `air_service_tier`                                                                                                                                                                              | the tier AIR requests upstream (`priority`, `flex`, ...)       |
| `air_response_header_timeout`, `air_first_token_timeout`, `air_commit_deadline`, `air_attempt_reserve`, `air_drain_timeout`, `air_attempt_timeout_ban`                                          | per-model budgets, overriding the credential's                 |
| `air_passthrough_responses`, `air_passthrough_messages`, `air_websocket_responses`, `air_supports_vision`, `air_supports_audio_input`, `air_supports_video_client`, `air_supports_video_server` | tri-state: a pointer, so `false` is a statement, not "inherit" |
| `air_drain_upstream_on_abort`                                                                                                                                                                   | per-model, overriding the credential's; absent = inherit it    |
| `air_reasoning_effort_map`                                                                                                                                                                      | `{client_effort: sent_effort, default: ...}`                   |
| `air_messages_reasoning`                                                                                                                                                                        | Messages thinking overrides for the model route                |

`air_messages_reasoning` can set `adaptive_effort` to an effort or `provider_default` (omit the
upstream effort), `allow_disabled: false` to reject disabled thinking in Messages, and
`budget_tiers` to an ascending array of `{min_tokens, effort}` entries starting at zero.
An empty array uses the router's built-in budget thresholds.

`adaptive_effort` applies only to explicit `thinking.type: adaptive` and only when the client omits
`output_config.effort`. Without either effort setting, the router uses its normal conversion default.
`provider_default` omits the upstream effort when the client hasn't chosen one. `budget_tiers`
applies to `thinking.type: enabled`. A request without `thinking` keeps its existing behavior.
The effort map runs after conversion.

The generic Messages-to-Chat conversion on OpenAI-compatible routes supports both effort settings.
For Claude and native-adaptive models such as MiniMax M4 that support adaptive thinking, only
`adaptive_effort` applies. Anthropic-compatible passthrough sends it as `output_config.effort`;
converting Claude through Chat and back (`passthrough_messages: false`) keeps the same
`adaptive_effort` effort.
OpenAI-compatible routes send it as `reasoning_effort`; the upstream must support that field
for the model. An explicit effort inside `thinking` also takes priority over the catalog default
on these adaptive models. On the Chat path, the effort map sees the selected value as-is, so a
mapping like `minimal: high` can match a catalog default of `minimal`. Anthropic passthrough
normalizes `minimal` to `low` and sends it without applying the Chat effort map. AIR-to-AIR proxy
routes leave effort selection to the downstream router. The `allow_disabled` check also applies
on passthrough and proxy routes.

The catalog loader logs invalid profiles, including unknown fields, with the model and credential.
It discards the invalid profile's effort settings and preserves a valid explicit `allow_disabled: false`.

`air_supports_audio_input`, `air_supports_video_client` and `air_supports_video_server` are per
(model, credential) media capabilities, like `air_weight` and `air_priority`: they are not folded onto
the model name, and an omitted key leaves the credential routed as before. A request carrying audio
input, a client-mode video request (`video_read` / `input_video_reference` with `execution: client`
or no `execution`, or a `video_url` / `input_video` content part), or a server-mode video request is
not routed to a credential of the model that declared the matching flag `false`; the credential is
excluded before selection and stays excluded on retries. When no permitted credential of the model
accepts the media, the router answers `400` (`Model <id>: no credential accepts ...`) without
calling any provider. Server-mode video (`execution: server`, Files API `file_id`) is always refused
with `400`: the router does not provide `/v1/files`.

The catalog side (`account-service`) must emit these three keys in `litellm_params` for the flags to
reach the router; at the time of writing it does not yet, so routes served from the database rely on
the router's default (unset = accepted).

`model_info.mode: "responses"` and `model_info.supports_vision` keep their LiteLLM meaning and are read as before;
`air_*` is only for what LiteLLM itself does not read.
