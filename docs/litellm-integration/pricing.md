# Model Pricing

Auto AI Router supports per-model cost calculation for spend logging. Prices are loaded from a JSON file or remote URL at startup, refreshed periodically in the background, and merged with any prices stored in the LiteLLM database.

## Configuration

```yaml
server:
  model_prices_link: "file://price.json"
  model_prices_sync_interval: 5m  # optional, default 5m
```

| Setting                             | Type     | Default | Description                                                 |
| ----------------------------------- | -------- | ------- | ----------------------------------------------------------- |
| `server.model_prices_link`          | string   | —       | Source of the price file. Empty disables file-based pricing |
| `server.model_prices_sync_interval` | duration | `5m`    | How often the source is re-read after startup               |

Both settings support `os.environ/VAR_NAME` substitution.

Accepted values for `model_prices_link`:

| Value                                                                                         | Description                   |
| --------------------------------------------------------------------------------------------- | ----------------------------- |
| `file://price.json`                                                                           | Relative path to a local file |
| `file:///data/prices.json`                                                                    | Absolute path                 |
| `https://prices.example.com/default.json`                                                     | Remote HTTPS URL              |
| `https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json` | LiteLLM's upstream prices     |

The file must be valid JSON and must not exceed 100 MB.

## Organization Price Profiles

`organization_policies` can bind a verified LiteLLM organization to an immutable USD tariff profile. These profiles use the same source schemes, size limit, and timeout behavior as `server.model_prices_link`, but they are loaded synchronously during startup and are not refreshed until process restart.

```yaml
organization_policies:
  - organization_id: os.environ/CLOUD_RU_ORGANIZATION_ID
    price_profile_id: cloud-ru-2026-09
    model_prices_link: /app/organization-prices/cloud-ru-2026-09.json
    model_allowlist:
      - openai/gpt-5.5-pro
    model_mappings:
      openai/gpt-5.5-pro: gpt-5.5-pro
    credential_denylist:
      - untrusted-provider-credential
```

The section is disabled when omitted. When present, it requires `litellm_db.enabled: true`, `litellm_db.is_required: true`, and `litellm_db.disable_spend_logs_write: false`.

Organization profile lookup uses the same two-pass matching as the default price registry: an exact key match first, then the normalized model name (trimmed, lowercased, with any `provider/` prefix stripped). AIR tries the request's public, canonical, routed, and real model IDs in that order, followed by every credential-specific real model name configured for the routed model, so a profile keyed by bare model names prices provider-prefixed public names (for example `glm-5.3-flash` prices `z-ai/glm-5.3-flash`) and a tariff keyed by a deployment-only real name prices the model regardless of which credential serves it. The actual matched row key is recorded as `billing_price_model_name`, used as the `$overrides` key, and re-resolved the same way after a retry switches credentials or when a DB price profile wins the rollout decision. It never falls back to the default registry or database prices; only the organization's own profile is consulted.

The organization tariff JSON is strict. Duplicate exact keys, unknown row fields, `null` rows, and empty price objects fail startup. An explicit free model must still include at least one recognized price field with a zero value.

When `model_allowlist` is omitted, the organization sees the global callable surface plus organization mapping keys, subject to matching profile prices in `/v1/models`. A callable request without a matching profile row returns `503` before provider selection. When `model_allowlist` is present and empty, the organization surface is empty. When present and non-empty, every listed ID must be routable and have a matching profile row at startup.

### Provider credential exclusion

Omit both `price_profile_id` and `model_prices_link` to use global AIR pricing and models with an organization credential denylist.

```yaml
organization_policies:
  - organization_id: os.environ/ORGANIZATION_ID
    credential_denylist:
      - cometapi01
      - cheapgpt-openai-key-1
```

This policy uses the standard model aliases, price lookup, and price refresh schedule. Key and team access restrictions still apply. SpendLogs retain the organization identity without a custom billing profile ID or digest.

The two tariff fields must be supplied together or omitted together. `model_allowlist` and nonempty `model_mappings` require a tariff profile. Policies with a tariff profile price requests only from that profile, using the normalized lookup described above.

Credential exclusions apply during request routing. The model catalog is unchanged. A request fails if every eligible provider credential is excluded.

`credential_denylist` contains exact case-sensitive provider credential names. Matching provider credentials are excluded from initial selection, session affinity, retries, and fallback. Router credentials remain eligible. The restriction follows a request through chained AIR routers. Unknown names are ignored locally and remain available to downstream routers.

The list accepts up to 1024 names and 65536 encoded bytes. Each name may contain up to 256 bytes. Empty names, duplicate names, and control characters fail configuration loading. An omitted or empty list preserves standard routing.

### Disabling automatic cache_control injection

An organization policy entry can also set `disable_auto_cache_control: true` to opt that organization out of the router's automatic Anthropic prompt-cache `cache_control` injection, independently of pricing or credential restrictions. See [Automatic Anthropic Prompt Caching](../advanced/session_sticky.md#automatic-anthropic-prompt-caching) for the full trigger conditions this overrides.

### Disabling force_stream_for_ttft

`server.force_stream_for_ttft` is a single global switch. To keep it on for everyone else but turn it off for one LiteLLM organization — for example, one whose provider contract forbids altering `stream` on its behalf — set `disable_force_stream_for_ttft: true` on that organization's entry under `organization_policies`:

```yaml
organization_policies:
  - organization_id: os.environ/NO_FORCED_STREAM_ORG_ID
    disable_force_stream_for_ttft: true
```

This field works with or without a tariff profile on the same entry, and does not require `price_profile_id` / `model_prices_link`. A request from an organization with no matching policy entry, or whose policy omits the field, keeps the global default.

### Adding the request cost to responses

An organization policy entry can set `response_cost_in_body: true` to add the request cost to that organization's responses, independently of pricing or credential restrictions. See [Request cost in the response](#request-cost-in-the-response).

### Refresh interval

Prices are read once at startup and then re-read in the background every `model_prices_sync_interval`. Set it to any Go duration string:

```yaml
server:
  model_prices_link: "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
  model_prices_sync_interval: 1h  # 30s, 15m, 1h, 24h ...
```

Behaviour:

- The interval applies only when `model_prices_link` is set. With an empty link no sync loop is started.
- The startup load happens immediately and does not wait for the first tick.
- A failed refresh (unreachable URL, unreadable file, invalid JSON) is logged as a warning and the previously loaded prices stay in the registry. The next tick retries.
- A successful refresh replaces the whole registry atomically; in-flight requests keep using the prices they already resolved.
- A missing or non-positive value falls back to the `5m` default.

Choosing a value:

| Source                                | Suggested interval | Rationale                                                                            |
| ------------------------------------- | ------------------ | ------------------------------------------------------------------------------------ |
| Local file mounted into the container | `5m` (default)     | Cheap to re-read; picks up edits without a restart                                   |
| Local file updated by an external job | `30s` – `1m`       | Shortens the window in which spend is logged with stale prices                       |
| Remote HTTPS URL (own infrastructure) | `5m` – `15m`       | Balances freshness against request volume against the price host                     |
| LiteLLM's upstream GitHub JSON        | `1h` – `24h`       | The file changes rarely, and frequent polling risks rate limiting on the remote host |

The effective interval is printed at startup:

```
26.08.26 10:15:03 [INFO] » Using model prices from link=file://price.json sync_interval=5m0s
```

Each successful refresh is logged at `debug` level (`Model prices updated`), so raise `server.logging_level` to `debug` when verifying that a new price file is actually picked up.

## Price File Format

The file is a JSON object where each key is a model name and each value is a price descriptor:

```json
{
  "gpt-4o-mini": {
    "input_cost_per_token": 1.5e-07,
    "output_cost_per_token": 6e-07
  },
  "gemini-2.5-flash": {
    "input_cost_per_token": 3e-07,
    "output_cost_per_token": 2.5e-06,
    "input_cost_per_audio_token": 1e-06,
    "output_cost_per_reasoning_token": 2.5e-06
  },
  "claude-opus-4-1": {
    "input_cost_per_token": 1.5e-05,
    "output_cost_per_token": 7.5e-05,
    "cache_read_input_token_cost": 1.5e-06,
    "cache_creation_input_token_cost": 1.875e-05,
    "cache_creation_input_token_cost_above_1hr": 3e-05,
    "cache_read_input_token_cost_above_200k_tokens": 3e-06,
    "cache_creation_input_token_cost_above_200k_tokens": 3.75e-05,
    "cache_creation_input_token_cost_above_1hr_above_200k_tokens": 6e-05
  },
  "imagen-4.0-fast-generate-001": {
    "output_cost_per_image": 0.02
  },
  "gpt-4o-search-preview": {
    "input_cost_per_token": 2.5e-06,
    "output_cost_per_token": 1e-05,
    "search_context_cost_per_query": {
      "search_context_size_low": 0.025,
      "search_context_size_medium": 0.0275,
      "search_context_size_high": 0.03
    }
  }
}
```

### Why prices are per 1 token

All per-token prices are expressed as cost per **one token** (not per 1 000 or per 1 million). This matches the format used by LiteLLM's `model_prices_and_context_window.json`, making it straightforward to use the upstream file directly or maintain a custom override file in the same format.

For reference:

- `$1.50 / 1M tokens` → `1.5e-06` (0.0000015)
- `$0.15 / 1M tokens` → `1.5e-07` (0.00000015)

### Available fields

| Field                                                         | Description                                                                                                                                                                              |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `input_cost_per_token`                                        | Regular input tokens                                                                                                                                                                     |
| `output_cost_per_token`                                       | Regular output tokens                                                                                                                                                                    |
| `input_cost_per_token_above_200k_tokens`                      | Input rate for tokens beyond the 200k threshold                                                                                                                                          |
| `output_cost_per_token_above_200k_tokens`                     | Output rate for tokens beyond the 200k threshold                                                                                                                                         |
| `input_cost_per_token_above_32k_tokens`                       | Full-session input rate when prompt exceeds 32k tokens                                                                                                                                   |
| `output_cost_per_token_above_32k_tokens`                      | Full-session output rate when prompt exceeds 32k tokens                                                                                                                                  |
| `input_cost_per_token_above_100k_tokens`                      | Full-session input rate when prompt exceeds 100k tokens                                                                                                                                  |
| `output_cost_per_token_above_100k_tokens`                     | Full-session output rate when prompt exceeds 100k tokens                                                                                                                                 |
| `input_cost_per_token_above_128k_tokens`                      | Full-session input rate when prompt exceeds 128k tokens                                                                                                                                  |
| `output_cost_per_token_above_128k_tokens`                     | Full-session output rate when prompt exceeds 128k tokens                                                                                                                                 |
| `input_cost_per_token_above_256k_tokens`                      | Full-session input rate when prompt exceeds 256k tokens                                                                                                                                  |
| `output_cost_per_token_above_256k_tokens`                     | Full-session output rate when prompt exceeds 256k tokens                                                                                                                                 |
| `input_cost_per_token_above_272k_tokens`                      | Full-session input rate when prompt exceeds 272k tokens                                                                                                                                  |
| `output_cost_per_token_above_272k_tokens`                     | Full-session output rate when prompt exceeds 272k tokens                                                                                                                                 |
| `input_cost_per_audio_token`                                  | Audio input tokens (falls back to `input_cost_per_token` if absent)                                                                                                                      |
| `output_cost_per_audio_token`                                 | Audio output tokens (falls back to `output_cost_per_token` if absent)                                                                                                                    |
| `input_cost_per_image_token`                                  | Image input tokens (PDF pages included; falls back to `input_cost_per_token`)                                                                                                            |
| `input_cost_per_video_token`                                  | Video input tokens (falls back to `input_cost_per_image_token`, then `input_cost_per_token`)                                                                                             |
| `output_cost_per_image_token`                                 | Image output tokens                                                                                                                                                                      |
| `output_cost_per_reasoning_token`                             | Reasoning/thinking tokens (falls back to `output_cost_per_token`)                                                                                                                        |
| `input_cost_per_cached_token`                                 | Cached prompt read cost (alias: `cache_read_input_token_cost`)                                                                                                                           |
| `cache_read_input_token_cost`                                 | LiteLLM-compatible alias for `input_cost_per_cached_token`                                                                                                                               |
| `cache_creation_input_token_cost`                             | Prompt cache write cost (falls back to `input_cost_per_token`)                                                                                                                           |
| `cache_read_input_token_cost_above_200k_tokens`               | Full-session cache read rate when prompt exceeds 200k tokens                                                                                                                             |
| `cache_creation_input_token_cost_above_200k_tokens`           | Full-session 5m/unclassified cache write rate above 200k                                                                                                                                 |
| `cache_creation_input_token_cost_above_1hr`                   | Anthropic 1h cache write rate (falls back to regular cache write rate)                                                                                                                   |
| `cache_creation_input_token_cost_above_1hr_above_200k_tokens` | Anthropic 1h cache write rate above 200k                                                                                                                                                 |
| `cache_read_input_token_cost_above_32k_tokens`                | Full-session cache read rate when prompt exceeds 32k tokens                                                                                                                              |
| `cache_creation_input_token_cost_above_32k_tokens`            | Full-session cache write rate when prompt exceeds 32k tokens                                                                                                                             |
| `cache_read_input_token_cost_above_100k_tokens`               | Full-session cache read rate when prompt exceeds 100k tokens                                                                                                                             |
| `cache_creation_input_token_cost_above_100k_tokens`           | Full-session 5m/unclassified cache write rate when prompt exceeds 100k tokens                                                                                                            |
| `cache_creation_input_token_cost_above_1hr_above_100k_tokens` | Full-session 1h cache write rate when prompt exceeds 100k tokens                                                                                                                         |
| `cache_read_input_token_cost_above_128k_tokens`               | Full-session cache read rate when prompt exceeds 128k tokens                                                                                                                             |
| `cache_creation_input_token_cost_above_128k_tokens`           | Full-session cache write rate when prompt exceeds 128k tokens                                                                                                                            |
| `cache_read_input_token_cost_above_256k_tokens`               | Full-session cache read rate when prompt exceeds 256k tokens                                                                                                                             |
| `cache_creation_input_token_cost_above_256k_tokens`           | Full-session cache write rate when prompt exceeds 256k tokens                                                                                                                            |
| `cache_read_input_token_cost_above_272k_tokens`               | Full-session cache read rate when prompt exceeds 272k tokens                                                                                                                             |
| `cache_creation_input_token_cost_above_272k_tokens`           | Full-session cache write rate when prompt exceeds 272k tokens                                                                                                                            |
| `cache_read_input_audio_token_cost`                           | Cached audio input rate (falls back to the selected cache read rate)                                                                                                                     |
| `cache_read_input_tokens_free`                                | Boolean. When `true`, every cached read is billed at zero — text and audio, implicit and explicit cache alike. Cache creation is still billed. See [Free cache reads](#free-cache-reads) |
| `explicit_cache_read_input_token_cost`                        | Explicit Cache Read rate (Alibaba/Qwen, `cache_type="ephemeral"`); falls back to `cache_read_input_token_cost` when unset                                                                |
| `explicit_cache_read_input_token_cost_above_32k_tokens`       | Full-session explicit cache read rate when prompt exceeds 32k tokens                                                                                                                     |
| `explicit_cache_read_input_token_cost_above_128k_tokens`      | Full-session explicit cache read rate when prompt exceeds 128k tokens                                                                                                                    |
| `explicit_cache_read_input_token_cost_above_256k_tokens`      | Full-session explicit cache read rate when prompt exceeds 256k tokens                                                                                                                    |
| `output_cost_per_cached_token`                                | Cached output tokens (falls back to `output_cost_per_token`)                                                                                                                             |
| `output_cost_per_prediction_token`                            | Accepted predicted-output tokens. Set it to bill predictions apart; without it the prediction counters are already covered by `completion_tokens` and add nothing                        |
| `output_cost_per_image`                                       | Cost per generated image (takes priority over `output_cost_per_image_token`)                                                                                                             |
| `search_context_cost_per_query`                               | Web Search cost per request/call, keyed by `search_context_size_*`                                                                                                                       |
| `web_search_billing_unit`                                     | `per_query` or `per_prompt` Web Search charging mode                                                                                                                                     |
| `tool_cost_per_call`                                          | Price per successful call: `code_execution`, `attachment_search`, `collections_search`, `web_fetch` (aliases `code_interpreter`, `document_search`, `file_search`, `fetch`)              |
| `x_search_cost_per_post`                                      | X Search price per fetched post (parent and quoted posts included, not de-duplicated)                                                                                                    |
| `x_search_cost_per_profile`                                   | X Search price per fetched user profile                                                                                                                                                  |
| `image_generation_tool_model`                                 | Price row (same price source) for a built-in `image_generation` tool, per image (e.g. `grok-imagine-image-2.0`) or by reported tool tokens                                               |
| `long_context_pricing_mode`                                   | `full_request_200k_inclusive`: from 200k prompt tokens (inclusive) the whole request uses the `*_above_200k_tokens` rates                                                                |
| `reasoning_tokens_additive`                                   | Boolean. `true` when the provider reports reasoning on top of `completion_tokens` instead of inside it                                                                                   |
| `reasoning_tokens_accounting`                                 | `auto`: reasoning semantics decided per response from `total_tokens`, falling back to `reasoning_tokens_additive`                                                                        |
| `rate`                                                        | Per-model markup/discount multiplier. Accepted and preserved so strict tariff decoding does not reject it, but **not yet applied** to cost calculation                                   |

## Cost Calculation

All providers return specialised token counts as **subsets** of the totals:

- `prompt_tokens` (Vertex AI, OpenAI) already includes `audio_input_tokens`, `cached_input_tokens`, input `image_tokens` and `video_input_tokens`
- `completion_tokens` (all providers) already includes `reasoning_tokens`, `audio_output_tokens`, prediction tokens
- Anthropic reports cache tokens separately; OpenAI-compatible APIs report them in prompt/input token details

To avoid billing the same tokens at two different rates, the calculator first computes **regular** (base-rate) token counts by subtracting all specialised sub-types, then adds each sub-type back at its own rate:

```
regular_input  = prompt_tokens - audio_input_tokens - cached_input_tokens - cache_creation_tokens
                               - image_tokens - video_input_tokens
regular_output = completion_tokens - audio_output_tokens - reasoning_tokens
                                   - accepted_prediction_tokens - rejected_prediction_tokens
                 (the prediction counters are subtracted only when
                  output_cost_per_prediction_token is set; otherwise they are
                  already paid for inside completion_tokens)

total = regular_input  × input_cost_per_token
      + regular_output × output_cost_per_token
      + audio_input_tokens  × input_cost_per_audio_token
      + image_tokens        × input_cost_per_image_token
      + video_input_tokens  × input_cost_per_video_token
      + audio_output_tokens × output_cost_per_audio_token
      + cached_text_tokens  × cache_read_input_token_cost
      + cached_audio_tokens × cache_read_input_audio_token_cost
        (explicit cache, cache_type="ephemeral": cached text × explicit_cache_read_input_token_cost instead)
      + cache_creation_5m_tokens × cache_creation_input_token_cost
      + cache_creation_1h_tokens × cache_creation_input_token_cost_above_1hr
      + cached_output_tokens   × output_cost_per_cached_token
      + reasoning_tokens            × output_cost_per_reasoning_token
      + accepted_prediction_tokens  × output_cost_per_prediction_token
      + rejected_prediction_tokens  × output_cost_per_token
        (both only when output_cost_per_prediction_token is set)
      + image_count × output_cost_per_image
      + web_search_requests × search_context_cost_per_query[search_context_size]
```

This means every token is billed **exactly once** regardless of how the provider reported it.

Prediction counters (`accepted_prediction_tokens` / `rejected_prediction_tokens`) follow that rule only
while the price row sets `output_cost_per_prediction_token`. Without it they carry no price of their own:
they are already part of `completion_tokens` and nothing is added back for them, so `prediction_cost` stays
zero. This matters for providers whose counters are speculative-decoding statistics rather than a separate
token class — Baseten reports counters that overlap `reasoning_tokens` and can exceed `completion_tokens`
altogether. The counters are still logged in `air.logs` and returned to the client; only the charge ignores
them.

### Web Search billing

Web Search is billed as a separate tool cost, not as tokens. The calculator reads LiteLLM-compatible `search_context_cost_per_query` prices and selects one of:

- `search_context_size_low`
- `search_context_size_medium`
- `search_context_size_high`

AIR gets the request size from `web_search_options.search_context_size` or from a `web_search` / `web_search_preview` tool definition. If the request does not specify a size, `medium` is used.

AIR charges only confirmed response usage:

- `usage.server_tool_use.web_search_requests`
- `usage.web_search_requests`
- `response.output[]` or `output[]` items with `type: "web_search_call"`
- Chat Completions `url_citation` annotations when that API contract confirms a search
- Vertex/Gemini `groundingMetadata.webSearchQueries`

Merely enabling a tool does not count as execution. A successful response with no confirmed usage is billed for zero searches. Streaming requests use the final provider usage or completed response output. An incomplete tool event is not billed.

`per_query` multiplies the configured price by the confirmed query count. `per_prompt` clamps any positive count to one charge. LiteLLM Gemini 2.x entries without an explicit unit use `per_prompt`, while Gemini 3.x entries explicitly use `per_query`.

The count and selected context size are written to spend metadata under `usage_object.server_tool_use` and `additional_usage_values.server_tool_use`; the tool cost is written to `cost_breakdown.web_search_cost` and included in `cost_breakdown.tool_usage_cost`.

### Built-in server-side tools (xAI)

xAI runs its server-side tools itself (Responses API; on Chat Completions only the implicit `attachment_search` over attached files) and reports the successful executions in `usage.server_side_tool_usage_details`. AIR reads that object from non-streaming responses and from the terminal stream event (`response.completed` or `response.incomplete`). On Chat Completions every usage chunk repeats the cumulative object and the last one wins, so repeated stream events are never summed.

| Counter                              | Billed with                                                                                                                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `web_search_calls`                   | `search_context_cost_per_query`, as Web Search above                                                                                                                                                                                        |
| `x_posts_fetched`, `x_users_fetched` | `x_search_cost_per_post`, `x_search_cost_per_profile`                                                                                                                                                                                       |
| `code_interpreter_calls`             | `tool_cost_per_call.code_execution`                                                                                                                                                                                                         |
| `document_search_calls`              | `tool_cost_per_call.attachment_search`                                                                                                                                                                                                      |
| `file_search_calls`                  | `tool_cost_per_call.collections_search`                                                                                                                                                                                                     |
| `image_generation_calls`             | the `image_generation_tool_model` row: generations (`ig_` items) at its default generation tier, edits (`ie_` items) each as its own edit request: edit tier plus one source image, the row's free source-image allowance applying per edit |
| `x_search_calls`, `mcp_calls`        | not billed per call (X Search bills fetched items; MCP, `view_image` and `view_x_video` only cost tokens); logged                                                                                                                           |

When the object is present, the counters it carries are authoritative, zeros included: a reported zero is not replaced by `web_search_call` output items (failed attempts) or citations. Without the object, or when it lacks `web_search_calls` / `image_generation_calls`, the usual fallbacks apply for that tool: completed `web_search_call` items and citations for Web Search, completed `image_generation_call` items for images. Alternative names of one tool (`code_interpreter`/`code_execution`, `file_search`/`collections_search`, `document_search`/`attachment_search`) are priced once. Tool charges are per unit and do not change with the long-context tier.

Spend metadata gets the counters in `usage_object.server_tool_use` (`x_search_calls`, `x_posts_fetched`, `x_users_fetched`, `code_execution_calls`, `attachment_search_calls`, `collections_search_calls`, `mcp_calls`, `image_generation_calls`, `image_edit_calls`) and the charges in `cost_breakdown` (`x_search_cost`, `code_execution_cost`, `attachment_search_cost`, `collections_search_cost`, `image_generation_tool_cost`). `cost_breakdown.tool_usage_cost` is the sum of all tool charges, Web Search included, and is already part of `total_cost`. The Kafka spend event carries the same fields (see `clickhouse/migrations/005_tool_usage_columns.sql`).

The provider's own cost of the request (xAI `usage.cost_in_usd_ticks` / `cost_in_nano_usd`, aggregators' `usage.cost`) is logged as `provider_reported_cost` for reconciliation only: it is never added to the billed price, and LiteLLM compatibility mode removes it from client responses. When AIR adds its own [request cost to the response](#request-cost-in-the-response), `usage.cost` carries only that.

### Built-in image_generation billed by tokens (OpenAI Responses)

A chat model on OpenAI's Responses API draws images with a separate image model and reports its tokens in `tool_usage.image_gen`, outside `usage`. To bill them, set `image_generation_tool_model` on the chat model's row; without it the images are free.

The price comes from the first of these rows that gives a cost above zero:

1. the image model the answer names in `tools[].model`;
2. the `image_generation_tool_model` row. Point it at the provider's default image model: it prices the models that have no row.

| Tokens       | Rate                                                         |
| ------------ | ------------------------------------------------------------ |
| Input text   | `input_cost_per_token`                                       |
| Input image  | `input_cost_per_image_token`, or else `input_cost_per_token` |
| Output image | `output_cost_per_image_token`                                |
| Output text  | `output_cost_per_token`                                      |

- Long-context tiers do not apply.
- Without a valid breakdown, input counts as text and output as image.
- If the row cannot price the usage by tokens, AIR tries its per-image price, as for xAI above. That needs an image count, which `responses_only` answers do not have. A report of zero tokens costs nothing.
- When nothing prices the images, a warning is logged once per billed model.
- A failed stream is billed by its `image_gen` report. A failed non-streaming answer is not billed when AIR calls the provider directly.

Spend metadata: the report and the image model are in `usage_object.server_tool_use.image_generation_tool_tokens`, the charge in `cost_breakdown.image_generation_tool_cost`, the row used in `spend_logs_metadata.billing_tool_price_model_name`.

### Cost margin

AIR can add a [LiteLLM-style margin](https://docs.litellm.ai/docs/proxy/provider_margins) to the calculated cost. It is off by default: enable it with `litellm_db.enable_cost_margin: true`, otherwise `cost_margin_config` and `model_cost_margin_config` are ignored and the raw cost is billed. The margin is set in `metadata.cost_margin_config`: keys are AIR credential types (`openai`, `vertex-ai`, ...) or `global`, values are a fraction (`0.10` = 10%) or `{"percentage": 0.10, "fixed_amount": 0.001}` (USD per request).

```json
{"cost_margin_config": {"global": 0.05, "openai": {"percentage": 0.1, "fixed_amount": 0.001}}}
```

A holder can set a margin for a model in `metadata.model_cost_margin_config`. Lookup tries the requested name, the public alias target or organization canonical name, the routing model ID, and the upstream model name, in that order. For each candidate, lookup ignores case and surrounding whitespace, tries the full name first, then tries the bare name without its provider prefix. When several qualified entries share a bare name, use a qualified name or configure an explicit bare-name entry.

Use `cost_margin_config.global` for the default across models. A model margin must be a number or an object. Use an explicit `0` to waive the margin for a model.

```json
{"cost_margin_config": {"global": 0.20}, "model_cost_margin_config": {"gpt-4o": 0.05}}
```

Within a layer the model wins over the provider, and the provider over `global`. The first layer that has the model, the provider or `global` wins; missing entities are skipped:

| Key          | Layers                           |
| ------------ | -------------------------------- |
| Team         | key → team → team's organization |
| Organization | key → organization               |
| Personal     | key → user                       |

The marked-up cost goes to `spend`, budgets and Kafka `total_cost`; `cost_breakdown` keeps `original_cost` and the `margin_*` fields. Failed requests with no usage are not charged `fixed_amount`. Changes apply once the auth cache entry expires.

### Request cost in the response

With `server.response_cost_in_body: true` AIR adds the request cost to the `usage` object of every client response on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/v1/images/generations` and `/v1/images/edits`, as OpenRouter does. An [organization policy](#adding-the-request-cost-to-responses) with `response_cost_in_body: true` does the same for one organization.

```json
"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0000125}
```

The cost is priced like `spend`: the same prices, organization profile and margin, in the unit of your price file, not rounded. A JSON response carries `spend` of its request when spend logging is on.

| Format            | Response     | Stream                                                        |
| ----------------- | ------------ | ------------------------------------------------------------- |
| Chat, Completions | `usage.cost` | `usage.cost` of every chunk with `usage`                      |
| Responses         | `usage.cost` | `response.usage.cost` of `response.completed` / `.incomplete` |
| Messages          | `usage.cost` | `usage.cost` of `message_delta`; `message_start` has none     |
| Embeddings        | `usage.cost` | —                                                             |
| Images            | `usage.cost` | `usage.cost` of every event with `usage` (`*.completed`)      |

A stream event is relayed once it is complete, without waiting for later ones (an image event with base64 data is held whole, a few MB): each one with `usage` carries the cost of the usage read so far, and the last value in the response is the total. Read the last one. It differs from `spend` when the total changes after that event: the provider fails or the connection drops later, AIR corrects the token counts at the end of the stream (an explicit final zero, or a count the streamed text outgrew). LiteLLM compatibility preserves AIR's accumulated cost on the usage events it sends.

A response without `usage`, an error and an event without usage carry no `cost`; AIR adds no `usage` or events of its own. In a stream, an event also carries none until AIR has read some usage from the stream, or for images the number of images: it cannot tell a report of all zeros from usage it could not read. A stream event still incomplete after AIR has buffered 64 MB of it passes unchanged, a provider's `cost` included. No `cost` does not mean nothing was charged: the spend log has the amount. Under the switch `usage.cost` is AIR's cost only: a provider's own `usage.cost` is replaced, or removed where AIR adds none, and stays in the spend log as `provider_reported_cost`. A router that answers another AIR router leaves the response as it is; the router that answers the client adds the cost. Responses over WebSocket are left as they are.

### Regular input tokens

Vertex AI and OpenAI include audio and cached tokens **inside** `prompt_tokens`. Anthropic reports cache reads and writes separately on the wire, so AIR first normalises Anthropic usage to an inclusive prompt total. The formula then uses the same semantics for every provider:

- Vertex/OpenAI: `100 prompt − 5 audio − 20 cached = 75 regular`, then +5 audio +20 cached at their rates
- Anthropic wire usage: `100 input + 20 cache read = 120 normalised prompt`; billing uses `120 − 20 cached = 100 regular`, then +20 cached at its rate

### Regular output tokens

Most providers include reasoning inside `completion_tokens`:

- OpenAI `o-series`: `completion_tokens_details.reasoning_tokens` is a subset of `completion_tokens`
- Vertex Gemini 2.5+: thinking tokens are included in `candidatesTokenCount`
- Anthropic with extended thinking: thinking tokens are included in `output_tokens`

The subtraction ensures reasoning is billed at `output_cost_per_reasoning_token` (not double-charged at the base output rate as well).

xAI reports reasoning **on top of** `completion_tokens` (`total_tokens = prompt + completion + reasoning`), while aggregators serving the same models (Requesty) fold it in. `reasoning_tokens_additive: true` skips the subtraction for a model, but one price row is shared by every credential serving it, so a fixed flag misbills one of the routes. With `reasoning_tokens_accounting: "auto"` AIR decides per response from the provider's `total_tokens`: equal to prompt + completion + reasoning means additive, equal to prompt + completion means included. A response that does not settle it (no `total_tokens`, e.g. an estimated aborted stream) falls back to `reasoning_tokens_additive`. In a stream the verdict comes from the chunk that last reported reasoning tokens, so an inconclusive final chunk also falls back rather than keeping an earlier chunk's verdict. The detected value is logged as `reasoning_tokens_accounting` in spend metadata.

### Tiered pricing (200k threshold)

Some models charge a higher rate once the context exceeds 200 000 tokens. When `input_cost_per_token_above_200k_tokens` is set:

```
below = min(prompt_tokens, 200_000)
above = prompt_tokens - 200_000          # only when prompt_tokens > 200_000

# regular tokens are split proportionally between below/above
regular_above = regular_input × above / prompt_tokens
regular_below = regular_input - regular_above

input_cost = regular_below × input_cost_per_token
           + regular_above × input_cost_per_token_above_200k_tokens
```

The same logic applies to output tokens using `output_cost_per_token_above_200k_tokens`.

Cache prices follow LiteLLM's full-session semantics: when `prompt_tokens > 200_000`, all cache read/write tokens use the matching `*_above_200k_tokens` rate. The 32k/100k/128k/256k/272k full-session cache fields take precedence over the 200k tier whenever configured, with the highest exceeded threshold winning (see "Long-context pricing" below).

### Long-context mode (`full_request_200k_inclusive`)

xAI bills the long-context rates for **all** tokens of a request once its prompt **reaches** 200k tokens. A price row opts into that rule with `long_context_pricing_mode: "full_request_200k_inclusive"`: from `prompt_tokens >= 200_000` (cached tokens included) regular input, cached input, output and reasoning are all billed at the `*_above_200k_tokens` rates (reasoning at `output_cost_per_token_above_200k_tokens`, even when the row sets `output_cost_per_reasoning_token`, which then applies below the threshold only), and below it at the base rates. The proportional split above is not used for such a row. The mode belongs to the price row, so it applies to every credential serving the model, an aggregator fallback included. Rows without the mode, or with an unrecognised value, keep the default 200k handling, and Gemini rows keep their exclusive full-session 200k tier. Higher configured full-session tiers (256k/272k/512k) still win.

### Long-context pricing (32k / 100k / 128k / 256k / 272k / 512k full-session tiers)

When the prompt exceeds one of these thresholds, the matching `*_above_<N>k_tokens` rate applies to the **full session** rather than only the tokens beyond the threshold — the prompt size selects the tier for regular input, output, cache reads, and cache writes. At exactly the threshold, base rates still apply (the check is strictly "greater than").

272k was added first for models such as GPT-5.6; 32k/128k/256k were added for Alibaba Cloud models (Qwen 3.x, GLM) whose published pricing is a flat rate per input-length bracket (e.g. 0–32k / 32k–128k / 128k–256k / >256k) rather than an incremental rate for the overflow. 512k was added for MiniMax-M3, whose pricing depends on total input token count with a 512k threshold. 100k was added for Claude Haiku 5.5, which has two rate cards chosen by prompt length: a prompt longer than 100k tokens (input, cache reads and cache writes together) moves input, output, cache reads and both cache-write TTLs to the second card. It is the only tier with its own 1-hour cache-write rate, `cache_creation_input_token_cost_above_1hr_above_100k_tokens`; the other tiers bill 1-hour writes at their single cache-write rate.

A price entry may configure any subset of these six thresholds (e.g. only 32k and 256k, skipping 128k). For each cost component (input, output, cache read, cache write) independently, AIR picks the **highest configured threshold that the prompt exceeds**, in descending order 512k → 272k → 256k → 128k → 100k → 32k, and skips any threshold whose rate field isn't set. If none of the six apply, cost calculation falls back to the 200k proportional tier described above, then to the base rate.

Example: a model with only `input_cost_per_token_above_128k_tokens` and `input_cost_per_token_above_256k_tokens` set bills a 150k-token prompt at the 128k rate and a 300k-token prompt at the 256k rate; a 100k-token prompt still uses the base rate.

### Specialised token types

| Type                 | Formula                                                                                                                                                                                                                                                                                                                                                           |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audio input          | `audio_input_tokens × input_cost_per_audio_token` (falls back to regular input rate)                                                                                                                                                                                                                                                                              |
| Audio output         | `audio_output_tokens × output_cost_per_audio_token` (falls back to regular output rate)                                                                                                                                                                                                                                                                           |
| Cached read          | Cached text uses `cache_read_input_token_cost`; cached audio uses `cache_read_input_audio_token_cost` with fallback to the selected cache read rate                                                                                                                                                                                                               |
| Explicit cached read | Only when `cache_type="ephemeral"`: cached text uses `explicit_cache_read_input_token_cost` (full-session tiers 32k/128k/256k); cached audio uses `cache_read_input_audio_token_cost`, falling back to the explicit rate; with no explicit rate configured, the implicit cached-read rates apply. Reported as `explicit_cache_read_cost`, not `cached_input_cost` |
| Cache creation       | 5m and unclassified tokens use `cache_creation_input_token_cost`; 1h tokens use `cache_creation_input_token_cost_above_1hr`; both fall back safely                                                                                                                                                                                                                |
| Reasoning            | `reasoning_tokens × output_cost_per_reasoning_token` (falls back to regular output rate)                                                                                                                                                                                                                                                                          |
| Accepted prediction  | `accepted_prediction_tokens × output_cost_per_prediction_token`; nothing when the row leaves `output_cost_per_prediction_token` unset (they are inside `completion_tokens`)                                                                                                                                                                                       |
| Rejected prediction  | `rejected_prediction_tokens × output_cost_per_token`, only alongside a set `output_cost_per_prediction_token`; otherwise nothing (inside `completion_tokens`)                                                                                                                                                                                                     |
| Image input          | `image_tokens × input_cost_per_image_token` (falls back to regular input rate)                                                                                                                                                                                                                                                                                    |
| Video input          | `video_input_tokens × input_cost_per_video_token` (falls back to the image input rate, then regular input rate)                                                                                                                                                                                                                                                   |
| Images               | `image_count × output_cost_per_image` OR `output_image_tokens × output_cost_per_image_token`                                                                                                                                                                                                                                                                      |
| Web Search           | `billable_web_search_count × search_context_cost_per_query[search_context_size]`, with `per_prompt` clamped to one                                                                                                                                                                                                                                                |

### Free cache reads

`cache_read_input_tokens_free: true` marks a model whose provider does not charge for cache hits. With it set:

- cached text tokens cost `0` — `input_cost_per_cached_token`, `cache_read_input_token_cost` and their tiered variants are ignored;
- cached audio tokens cost `0` — `cache_read_input_audio_token_cost` is ignored as well;
- explicit cache reads (`cache_type="ephemeral"`) cost `0` — `explicit_cache_read_input_token_cost` and its tiers are ignored;
- cache **creation** is unaffected and is still billed at `cache_creation_input_token_cost` (and `_above_1hr`).

Cached tokens are still subtracted from `regular_input`, so they are not billed at the input rate either.

> **Behaviour change (PR #262).** Before this release the flag zeroed only the cached **text** rate: when a model also had `cache_read_input_audio_token_cost` set, cached audio tokens were still billed at that rate. They are now free as well, consistent with the flag's meaning. Models without `cache_read_input_audio_token_cost` are unaffected — their cached audio fell back to the (zero) text rate already.

## How Prices Are Loaded

Loading is handled by `internal/models/price_loader.go`:

1. The value of `model_prices_link` is inspected to determine the source:
   - Paths starting with `file://` or containing no `://` are read from disk.
   - Paths starting with `http://` or `https://` are fetched via HTTP with a 100 MB limit.
2. The JSON is parsed into a `map[string]*ModelPrice`.
3. Every key is **normalised**: the provider prefix is stripped and the name is lowercased.
   - `"openai/gpt-4-turbo"` → `"gpt-4-turbo"`
   - `"vertex_ai/gemini-2.5-pro"` → `"gemini-2.5-pro"`
   - If two keys normalise to the same string, the last one wins and a warning is logged.
4. The resulting map is stored in a `ModelPriceRegistry` (thread-safe, `sync.RWMutex`).
5. A background goroutine repeats steps 1-4 every `server.model_prices_sync_interval` until shutdown — see [Refresh interval](#refresh-interval).

### DB price merging

When the LiteLLM database is enabled, prices defined in `LiteLLM_ModelTable` are merged on top of the file-based registry via `MergeDB`. Database prices take precedence for any model that appears in both sources. The file-based prices remain intact for all other models.

Two independent loops write to the registry: the price-file refresh (`server.model_prices_sync_interval`, default `5m`) replaces the whole map, while the DB model-table sync (`litellm_db.db_model_sync_interval`, default `1m`) merges DB prices back on top. A model that exists only in the database is therefore absent from the registry between a file refresh and the next DB sync. With spend logging enabled such a request is rejected with `503 Model pricing unavailable`, so keep `model_prices_sync_interval` at or above `db_model_sync_interval` when DB-only models are in use.

Cache writes are read from `cache_creation_tokens` or the OpenAI-compatible `cache_write_tokens` alias in both Chat Completions and Responses API usage objects.
Anthropic's `cache_creation_token_details` (`ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`) is preserved in spend-log metadata while the existing aggregate cache-creation token columns remain backward-compatible. Gemini cached-audio counts are taken from `cacheTokensDetails` when the provider supplies a modality breakdown.

Alibaba/Qwen reports explicit-cache mode in `usage.prompt_tokens_details.cache_type` (`"ephemeral"`) and its cache writes in `cache_creation.ephemeral_5m_input_tokens`. Its Responses API reports the mode only per billing line, in `usage.x_details[].prompt_tokens_details.cache_type`; it applies only when all lines that read the cache or carry a mode agree on it. `cache_type` decides between the explicit and implicit cache-read tariffs and is stored in spend-log metadata and in the Kafka event. When a response carries only `ephemeral_5m_input_tokens` (no aggregate `cache_creation_input_tokens`), those tokens are billed as cache creation rather than as regular input.

### Spend storage contract

AIR keeps LiteLLM's upstream PostgreSQL schema unchanged. `LiteLLM_SpendLogs.spend` and the daily user, team, organization, and end-user tables contain the total cost. Cache, Web Search and input modality breakdowns are stored in `LiteLLM_SpendLogs.metadata` (`usage_object.prompt_tokens_details.image_tokens` / `audio_tokens` / `video_tokens`, `cost_breakdown.image_cost` / `audio_input_cost` / `video_input_cost`).

Kafka and ClickHouse expose the same breakdown as typed fields, including `web_search_requests` and `web_search_cost`. Use that analytics path when structured reconciliation by usage type is required.

### Lookup

When a request completes, the router calls `GetPrice(modelName)` which normalises the name and returns the `*ModelPrice`. If no entry is found, cost calculation is skipped, `spend` is stored as `0`, and the metadata cost breakdown is omitted.

## DeepSeek native web tools (deepseek_web_search, deepseek_read_url)

On a DeepSeek credential with `deepseek_tools: true` (and a DeepSeek model), the
router passes DeepSeek's own server tools `deepseek_web_search` and
`deepseek_read_url` through to the provider in Chat Completions and Responses
API requests (streaming and non-streaming). DeepSeek runs them inside the
request and bills only the tokens the results add to the context; the calls
themselves are free and are logged in `deepseek_search_calls`,
`deepseek_fetch_calls` and `deepseek_image_search_calls` instead of
`web_search_requests`. The Kafka/ClickHouse fields (and the spend event) are
always present and are `0` when no native tool ran; the `server_tool_use` object
of the request's logged `usage_object` metadata includes them only when they
are non-zero. On any other credential (including other providers
serving DeepSeek models) the native tools are dropped as before. `web_search`,
`web_search_preview` and `web_fetch` keep using the router-run adapter described
below.

## The router-run DeepSeek Search and Fetch tools

DeepSeek's flash model cannot run the built-in `web_search` tool itself: a Chat Completions request carrying it is rejected (HTTP 422), and `web_fetch` is ignored — the model answers that it cannot search the web. DeepSeek runs both as separate REST endpoints outside the chat protocol:

```
POST {base_url}/v1/tools/search   {"query": ..., "count": ..., "ori_question": ..., "localization": ..., "need_content": ...}
POST {base_url}/v1/tools/fetch   {"url": ...}
```

So for those models the **router** runs the tools. A credential opts in with `deepseek_tools: true`, and the router:

1. replaces the client's built-in `web_search` / `web_fetch` tools with ordinary function tools, so the model can only reach them by calling a function;
2. runs the tool itself with the credential's key (`Authorization: Bearer …`) and the credential's proxy;
3. hands the result back as a tool result and asks the model again — the loop is bounded by `server.deepseek_tools.max_steps`;
4. bills the tool calls apart from the model's tokens.

The takeover happens before the Responses-to-Chat conversion, because the conversion drops every built-in tool: the adapter's replacement is an ordinary function tool, which the conversion keeps.

### What is billed

| Call   | Billed when                              | Price                                                                    |
| ------ | ---------------------------------------- | ------------------------------------------------------------------------ |
| Search | HTTP 200 and a non-empty `results` array | `search_context_cost_per_query` (the context size the request asked for) |
| Fetch  | HTTP 200 and a non-empty `content`       | `tool_cost_per_call.fetch`                                               |

A failed call, a timeout and an empty result cost nothing. `need_content: true` inside a search does **not** create a Fetch charge — a Fetch is billed only for its own successful REST call, so a Search followed by a Fetch costs both. The price is per call, independent of `count` and of the number of pages found. A search's peak/off-peak schedule does not change the tool price.

The model's own tokens are billed as usual, for **every** step of the loop: the steps are separate upstream requests, and the client is charged for all of them. The loop's token counts are summed (the router's own merge helpers replace a counter rather than add to it, which is right for a stream but wrong for a loop), and the tool counters are added to the provider's.

### Limits

DeepSeek counts the limits per account, not per key, and the two tools have separate pools (100 QPS for Search, 25 QPS for Fetch; Fetch is additionally capped per domain). The router keeps the pools per account in Redis, so the limit is shared by the router's replicas and the platforms, and the pools fall back to in-process counters when Redis is unavailable. A 429 or a 5xx is retried with a delay (`server.deepseek_tools.max_retries`); other 4xx answers are not retried.

### Configuration

```yaml
server:
  deepseek_tools:
    request_timeout: 30s
    search_qps: 100
    fetch_qps: 25
    max_steps: 8
    max_retries: 2

credentials:
  - name: deepseek-aionov-chatgpt-1@aori.com
    type: openai
    base_url: https://api.deepseek.com
    api_key: os.environ/KEY11
    deepseek_tools: true   # the provider runs its own Search and Fetch tools
```

The adapter is off for every request that did not ask for one of the built-in tools, and for every credential without the opt-in. `server.deepseek_tools.enabled: false` is the kill-switch: the adapter stops entirely, for a provider outage or a runaway cost.

## The router-run Moonshot Search, Search Pro and Fetch tools

Moonshot's models cannot run the built-in search tools themselves: the built-in `$web_search` was switched off on 2026-10-20, and its replacement is Moonshot's own REST APIs, which are outside the chat protocol and which a model cannot reach by itself:

```
POST {base_url}/v1/tools/search       {"text_query": ..., "limit": ..., "timeout_seconds": ..., "include_content": ...}
POST {base_url}/v1/tools/search_pro   {"text_query": ..., "limit": ..., "timeout_seconds": ..., "include_content": ..., "sites": [...], "time_window": ...}
POST {base_url}/v1/tools/fetch        {"url": ...}
```

So for those models the **router** runs the tools. A credential opts in with `moonshot_tools: true`, and the router:

1. replaces the client's built-in `web_search` / `web_search_pro` / `web_fetch` tools with ordinary function tools, so the model can only reach them by calling a function;
2. runs the tool itself with the credential's key (`Authorization: Bearer …`) and the credential's proxy;
3. hands the result back as a tool result and asks the model again — the loop is bounded by `server.moonshot_tools.max_steps`;
4. bills the tool calls apart from the model's tokens.

The takeover happens before the Responses-to-Chat conversion, because the conversion drops every built-in tool: the adapter's replacement is an ordinary function tool, which the conversion keeps.

The client's own function tools are left alone: the upstream serves them, and the router does not run a client's tools on its behalf.

### What is billed

| Call       | Billed when                                          | Price                      |
| ---------- | ---------------------------------------------------- | -------------------------- |
| Search     | HTTP 200 and a non-empty `search_results` array      | `search_cost_per_call`     |
| Search Pro | HTTP 200 and a non-empty `search_results` array      | `search_pro_cost_per_call` |
| Fetch      | HTTP 200 and a non-empty `markdown` (after trimming) | `fetch_cost_per_call`      |

A failed call, a timeout, an empty result and the provider's own error code (`markdown_not_found`) cost nothing. `include_content: true` inside a search does **not** create a Fetch charge — a Fetch is billed only for its own successful REST call, so a Search followed by a Fetch costs both. The price is per call, independent of `limit` and of the number of pages found.

The operation's type is decided by the call the router actually made, which is why the three counters are kept apart: `moonshot_search_requests`, `moonshot_search_pro_requests` and `moonshot_fetch_requests`.

The model's own tokens are billed as usual, for **every** step of the loop: the steps are separate upstream requests, and the client is charged for all of them. The loop's token counts are summed, and the tool counters are added to the provider's.

### The tool price document

The prices of the tools the router runs are **not** the model's token prices: they answer a different question ("what does the router's own call to a provider's search API cost") and are billed from different counters. They therefore live in a separate document, named by `server.tool_prices_path`:

```json
{
  "tool_prices": {
    "moonshot": {
      "search_cost_per_call": 0.013,
      "search_pro_cost_per_call": 0.013,
      "fetch_cost_per_call": 0.013,
      "rate": 1.3
    }
  }
}
```

The three `cost_per_call` values are the **final client prices**: the rate is already folded into them and is **not** applied again. The rate is kept in the document because it is what the tariff is derived from — the same shape the model prices use — so that a reader can see that $0.013 is $0.01 × 1.3 and not a typo.

One successful Basic search, one Pro search and one Fetch cost $0.039 between them, plus the tokens of every step of the loop.

Without the document the router's tool calls are free: an absent `tool_prices_path` is not an error.

### Limits

Moonshot counts the limits per account, not per key, and the three tools have separate pools (100 QPS for Search, 100 QPS for Search Pro, 25 QPS for Fetch). The router keeps the pools per account in Redis, so the limit is shared by the router's replicas and the platforms, and the pools fall back to in-process counters when Redis is unavailable. A 429 or a 5xx is retried with a delay (`server.moonshot_tools.max_retries`); other 4xx answers are not retried.

### Configuration

```yaml
server:
  moonshot_tools:
    request_timeout: 30s
    search_qps: 100
    search_pro_qps: 100
    fetch_qps: 25
    max_steps: 8
    max_retries: 2
  tool_prices_path: /app/tool_prices.json

credentials:
  - name: moonshotai-nzhuchenko-01
    type: openai
    base_url: https://api.moonshot.ai/v1
    api_key: os.environ/KEY02
    moonshot_tools: true   # the provider runs its own Search, Search Pro and Fetch tools
```

The adapter is off for every request that did not ask for one of the built-in tools, and for every credential without the opt-in. `server.moonshot_tools.enabled: false` is the kill-switch: the adapter stops entirely, for a provider outage or a runaway cost.

The whole exchange — the client's request, the router's call to Moonshot, the tool result going back to the model and the spend row — is shown with real bodies in [docs/moonshot-tools.md](../moonshot-tools.md).

## Organization, team and key price overrides

The global price document accepts an optional `$overrides` object. Use LiteLLM organization and team IDs and the stored SHA-256 token hash for key IDs.

```json
{
  "model-a": { "input_cost_per_token": 0.000002, "output_cost_per_token": 0.000008 },
  "$overrides": {
    "organizations": { "org-42": { "model-a": { "input_cost_per_token": 0.0000015 } } },
    "teams": { "team-7": { "model-a": { "output_cost_per_token": 0.000006 } } },
    "keys": { "<token-hash>": { "model-a": { "input_cost_per_token": 0 } } }
  }
}
```

Each request starts with its usual billing row, including a strict organization tariff when configured. Use the name of that price row in the override. Each scalar cost field inherits independently from the base row, then the organization, team and key in that order. Master keys use base pricing. Overrides apply to accessible models only. The existing calculator's fallback rules for zero-valued specialized rates still apply. Object and array fields such as tool price maps and image tiers belong in the base row.

Deploy the updated router before publishing an extended price file. A running router retains its previous prices if a refresh rejects an invalid override.
