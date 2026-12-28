# vLLM

A self-hosted [vLLM](https://docs.vllm.ai/) server is supported through the
dedicated `vllm` credential type. It speaks the OpenAI wire protocol, so requests
and responses pass through unconverted, exactly like `type: openai`. It is a type
of its own so that spend logs and daily aggregates record the provider as `vllm`,
and so that vLLM-only behaviour (per-model default parameters, below) never applies
to other OpenAI-compatible providers.

## Configuration

```yaml
credentials:
  - name: "vllm_ray"
    type: "vllm"
    base_url: "http://vllm.internal:8000/v1"
    rpm: -1
    tpm: -1
```

`base_url` is required. `api_key` is optional: vLLM is usually run without
`--api-key`, and in that case no `Authorization` header is sent at all.

`hosted_vllm` (LiteLLM's name for the provider) is accepted as an alias for `vllm`.

## Responses API

vLLM serves `/v1/responses` natively, so a Responses API request is forwarded to it
unchanged (the real model name replaces the model group name) rather than being converted
into a Chat Completions request. Set `passthrough_responses: false` on a model to convert instead.

## Messages API

vLLM 0.11.1 and later also serve the Anthropic Messages API (`/v1/messages`,
`/v1/messages/count_tokens`), but AIR **converts** a `/v1/messages` request into a Chat
Completions request by default, as LiteLLM does for `hosted_vllm`. vLLM converts a Messages
request into a chat completion internally anyway, and the conversion in AIR keeps what a
relayed Messages body would skip:

- the deployment's [default parameters](#default-parameters) (`chat_template_kwargs`,
  `temperature`, ...), `reasoning_effort_map` and the empty-`tools` cleanup, which apply to
  Chat Completions and Responses bodies only;
- the [loop gate](../advanced/loop_gate.md) restarting a looping generation (a relayed
  Messages stream can only be cut).

Set `passthrough_messages: true` on a model to relay `/v1/messages` to vLLM as is. vLLM's
thinking signatures are random values, so relaying keeps no verifiable signature either.

## Rerank

A vLLM server started with a reranker (for example `BAAI/bge-reranker-v2-m3`) serves
`/v1/rerank`, and AIR forwards `POST /v1/rerank` (also `/rerank`) to it:

```yaml
credentials:
  - name: "vllm_rerank"
    type: "vllm"
    base_url: "http://rerank.internal:8000/v1"
    rpm: -1
    tpm: -1

models:
  - name: "bge-reranker-v2-m3"
    credential: "vllm_rerank"
```

The request body is forwarded as sent, with only `model` replaced by the credential's upstream
model id, so every vLLM rerank parameter (`top_n`, `return_documents`, `truncate_prompt_tokens`,
...) reaches the server. The reply comes back unconverted except for `model`, which names the
public model; LiteLLM response compatibility does not rewrite it. `stream: true` is rejected
with 400. `/v2/rerank` and the Score API (`/v1/score`) are not served.

The same endpoint works through `openai`, `proxy` and `air` credentials, whose upstream takes
the path and body as they are. A model served by any other provider type answers 400.

A rerank request is billed for input tokens only, at the model's `input_cost_per_token`:

- vLLM reports them as `usage.prompt_tokens` next to `usage.total_tokens`;
- releases from before that field, and other servers, report `usage.total_tokens` alone, and
  that total is billed as input;
- a successful reply without usage is billed on the request's own estimate (the query counted
  once per document) and logged as a warning.

Spend rows carry the call type `arerank` (daily endpoint `/rerank`). The tokens also feed the
credential and model TPM. A `commit_deadline` does not apply to rerank requests, as it does not
to embeddings.

## Using a LiteLLM database

Deployments read from the LiteLLM database (`LiteLLM_ProxyModelTable`) with
`custom_llm_provider: hosted_vllm` become `vllm` credentials automatically. See
[LiteLLM Database](../litellm-integration/litellm_db.md#models-from-the-litellm-database)
for how names, aliases and default parameters are imported.

## Text-only models and images

A vLLM model without a vision encoder (GLM, gpt-oss) rejects image inputs with `400`.
Mark such models with `supports_vision: false` and choose what AIR does with the images —
reject early, strip them, or have a vision model describe them. See
[Vision Fallback](../advanced/vision_fallback.md).

## Looping generations

Reasoning models sometimes repeat the same passage until `max_tokens`. The loop gate
watches streamed vLLM generations, reports such loops and can restart or cut them. See
[Loop Gate](../advanced/loop_gate.md).

## Default parameters

A LiteLLM deployment can carry default request parameters in its `litellm_params`
(for example `chat_template_kwargs: {enable_thinking: false}`, `temperature`,
`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`,
`repetition_penalty`, `max_tokens`, `seed`). For `vllm` credentials AIR fills these
into `/chat/completions` requests **only when the client did not send the same key**,
which is the precedence LiteLLM uses (the request wins over the deployment). A deployment
`max_tokens` is likewise not added when the client sent `max_completion_tokens`.
Embeddings, the passed-through `/v1/responses` and other endpoints never receive them.

Defaults are read from the LiteLLM database only; there is no YAML setting for them.

## Errors and reasoning effort

A `400` from a `vllm` credential is not replayed on the other replicas of the model:
every replica runs the same template and limits, so it would fail the same way. See
[Retries and Request Cleanup](../advanced/retry.md#why-vllm-does-not-retry-400) to
change this.

When a chat template accepts only some `reasoning_effort` values, set
`reasoning_effort_map` on the model so client values are rewritten instead of
rejected. See [Reasoning effort mapping](../advanced/retry.md#reasoning-effort-mapping).
