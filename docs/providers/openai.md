# OpenAI

## Configuration

```yaml
credentials:
  - name: "openai_main"
    type: "openai"
    api_key: "sk-proj-xxxxx"
    base_url: "https://api.openai.com"
    rpm: 100
    tpm: 50000
```

## Required Fields

| Field      | Description                                     |
| ---------- | ----------------------------------------------- |
| `api_key`  | OpenAI API key (supports `os.environ/VAR_NAME`) |
| `base_url` | API base URL (`https://api.openai.com`)         |

## Azure OpenAI

For Azure OpenAI, use the same `openai` type with the Azure endpoint:

```yaml
credentials:
  - name: "azure_openai"
    type: "openai"
    api_key: "os.environ/AZURE_OPENAI_KEY"
    base_url: "https://your-resource.openai.azure.com/openai/v1"
    rpm: 100
    tpm: 50000
```

OpenAI and Azure OpenAI answer 400 to `context_management`, which Claude Code sends, on Chat
Completions. The router removes it there for `api.openai.com` and for resource hosts under
`openai.azure.com`, `cognitiveservices.azure.com` and `services.ai.azure.com`. An Azure resource
behind your own domain is not recognized: such a request still fails there.

For native Responses WebSockets, configure the deployment name and enable the transport:

```yaml
models:
  - name: gpt-6-astra
    model: your-astra-deployment
    credential: azure_openai
    passthrough_responses: true
    websocket_responses: true
```

The router connects to `wss://your-resource.openai.azure.com/openai/v1/responses`
with the credential's API key as a Bearer token. See the
[Azure WebSocket guide](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/websockets)
and [router session limits](../advanced/responses.md#native-upstream-mode).

## Mistral

Use Mistral's OpenAI-compatible endpoint: it answers with a string `content` and the reasoning in
`reasoning_content`, while the native `https://api.mistral.ai` endpoint sends a reasoning
model's `content` as a list of parts.

```yaml
credentials:
  - name: "mistral"
    type: "openai"
    api_key: "os.environ/MISTRAL_API_KEY"
    base_url: "https://api.mistral.ai/openai"

models:
  - name: "mistral-large-4-0"
    credential: "mistral"
    passthrough_responses: false
```

Mistral rejects `thinking_blocks` and `reasoning` on an assistant message and takes earlier
reasoning back only in `reasoning_content`. For a credential on this endpoint the router moves the
reasoning of each assistant message there, so an Anthropic client such as Claude Code can replay
its thinking on `/v1/messages`.

Mistral also rejects `context_management` and Anthropic's `cache_control` markers, which Claude Code
puts on its system prompt and last message. The router removes both for this endpoint. Mistral caches a
repeated prefix without the markers and reports it in `cached_tokens`.

The endpoint has no Responses API (`POST https://api.mistral.ai/openai/v1/responses` answers 404): set
`passthrough_responses: false` for each Mistral model, since a `type: openai` credential forwards
Responses requests natively by default, and leave `responses_only` off.

`ministral` (other than its `reasoning` variants), `codestral`, `voxtral` and `mistral-large-2512`
models do not reason and reject `reasoning_effort`, so by default the thinking controls of a
`/v1/messages` request are not turned into one for them (see
[Models that do not reason](../advanced/retry.md#models-that-do-not-reason)).

## Z.AI (Zhipu GLM)

Z.AI's OpenAI-compatible endpoint (`https://api.z.ai/api/paas/v4/`) ignores `thinking_blocks` on an
assistant message and reads earlier reasoning only from `reasoning_content`.

```yaml
credentials:
  - name: "zai"
    type: "openai"
    api_key: "os.environ/ZAI_API_KEY"
    base_url: "https://api.z.ai/api/paas/v4/"

models:
  - name: "glm-5.4"
    model: "glm-5.4"
    credential: "zai"
    passthrough_responses: false
```

For a credential on this host the router adds `reasoning_content` (the text of the message's
`thinking_blocks` joined in order) to each assistant message that carries thinking blocks, and
leaves the blocks in place so an Anthropic client can still replay them on `/v1/messages`.

Whether Z.AI itself keeps that history reasoning ("preserved thinking") decides what the
prompt-token estimate counts, so a request is not rejected for input the provider drops. Z.AI
keeps it on GLM-5.4 and newer on every endpoint; older models keep it only on the Coding Plan
endpoint (`https://api.z.ai/api/coding/paas/v4`), and on the standard API only when the request
sends `"thinking": {"clear_thinking": false}`. A `clear_thinking` the client states wins over those
defaults: `false` keeps the history on any route, `true` asks Z.AI to clear it even on a model that
keeps it. A Chat Completions client's `thinking` object is forwarded as written, so to preserve
history on an older model over the standard API, have the client set `clear_thinking: false`; the
reasoning is then counted as input too. A `/v1/messages` client cannot ask for it: its `thinking`
controls become `reasoning_effort` for these models, so there preservation follows the model's own
default. On a route that does not preserve it, the request still carries `reasoning_content` (Z.AI
ignores it) and the estimate leaves it out.

Z.AI accepts only `low`, `high` and `max` as `reasoning_effort` and answers `400` to the other
levels; a `reasoning_effort_map` on the model rewrites them (see
[Retries and request cleanup](../advanced/retry.md#reasoning-effort-mapping)). The endpoint has no
Responses API: set `passthrough_responses: false` for each Z.AI model.

## Per-Model Configuration

Use the `models` section to control per-model behavior:

```yaml
models:
  - model: "gpt-4o-mini"
    rpm: 500
    tpm: 200000

  - model: "gpt-5.3-codex"
    passthrough_responses: true   # forward Responses API requests natively

  - model: "gpt-4o"
    passthrough_responses: false  # convert Responses API requests to Chat Completions
```

### `passthrough_responses`

Controls whether Responses API (`/v1/responses`) requests for this model are forwarded natively to the provider's `/v1/responses` endpoint instead of being converted to Chat Completions format.

| Value   | Behavior                                                                            |
| ------- | ----------------------------------------------------------------------------------- |
| `true`  | Forward to the provider's native Responses API                                      |
| `false` | Use the router's conversion path                                                    |
| omitted | `true` for `openai`, `vllm`, `proxy` and `air` credentials, `false` for other types |

## Responses API

For OpenAI-compatible credentials, the router uses the selected credential's default unless the model sets
`passthrough_responses` explicitly. For example, `gpt-4o-mini` on an `openai` credential uses native
`/v1/responses` by default. If that model is served by a Chat Completions-only backend, set
`passthrough_responses: false` for that deployment to convert the request to Chat Completions
and return the answer in Responses format.

See [Responses API documentation](../advanced/responses.md) for full details.

## Web Search Tools

Tool handling follows the outbound endpoint contract:

- Native `/v1/responses` passthrough keeps built-in tools and `tool_choice` unchanged, including `web_search`, `file_search`, `computer_use`, and `code_interpreter`.
- `/v1/chat/completions` converts `web_search` and `web_search_preview` to top-level `web_search_options` for models whose name contains `search-preview`, including `search_context_size` and `user_location`.
- Chat Completions requests for other models preserve `web_search`, `web_search_preview`, and matching `tool_choice` values for upstream validation. Ordinary function tools in the same request also remain unchanged.

```python
# Converted to web_search_options for Chat Completions
client.chat.completions.create(
    model="gpt-4o-search-preview",
    tools=[{"type": "web_search_preview", "search_context_size": "high"}],
    ...,
)

# Built-in tool is preserved for upstream validation
client.chat.completions.create(model="gpt-5.6-sol", tools=[{"type": "web_search"}], ...)
```

Other non-function tool types (e.g. `computer_use`, `code_execution`) are also dropped for OpenAI Chat Completions requests. They are handled by their respective providers (Vertex AI, Anthropic) when those backends are configured.
