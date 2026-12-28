# API Usage

Auto AI Router exposes an OpenAI-compatible API. Any client that works with the OpenAI API can be pointed at the router.

## Chat Completions

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Streaming

Add `"stream": true` to enable Server-Sent Events streaming:

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

## Using with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-your-master-key-here",
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## Anthropic Messages API

`POST /v1/messages` accepts Anthropic Messages requests and adapts them to the router's Chat Completions pipeline. Authentication, model routing, balancing, fallbacks, and usage accounting are the same as for `/v1/chat/completions`.

```bash
curl -X POST http://localhost:8080/v1/messages \
  -H "x-api-key: sk-your-master-key-here" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Set `"stream": true` to receive Anthropic-compatible `message_start`, content block, `message_delta`, and `message_stop` SSE events. Both `x-api-key` and `Authorization: Bearer ...` authentication are supported.

### PDF documents

A `document` block with a PDF is converted for the provider of the credential serving the request. The same block is accepted in `/v1/chat/completions` content.

| Provider format                                                        | `source.type: "base64"`          | `source.type: "url"`                                                                                                                                                                       |
| ---------------------------------------------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Anthropic                                                              | `document`                       | `document`                                                                                                                                                                                 |
| Gemini (Google AI Studio and Vertex AI)                                | `inlineData`                     | `fileData` with `application/pdf`                                                                                                                                                          |
| OpenAI Chat Completions (OpenAI, Azure, vLLM, Bedrock non-Claude, ...) | `file` part named `document.pdf` | Not supported: Chat Completions has no file URL. The provider answers 400; whether the request moves on to the model's other credentials follows the [retry policy](../advanced/retry.md). |

The model itself must support PDF input. A `document` inside a `tool_result` is not converted, so only the Anthropic format reads it: an OpenAI Chat Completions provider answers 400 (`Invalid value: 'document'`), which the [retry policy](../advanced/retry.md) may repeat on the model's other credentials, and Gemini drops it without an error. Send such a PDF in a user message instead.

### Classifier refusals

When Claude declines a request **before any output**, `/v1/chat/completions` and
`/v1/responses` answer HTTP 400 with `code: "content_policy_violation"`, streaming
or not: the same error as a prompt blocked by Azure OpenAI or Gemini.
`/v1/messages` keeps Anthropic's own HTTP 200 with `stop_reason: "refusal"`.

| Block             | `/v1/chat/completions`, `/v1/responses` | `/v1/messages`                |
| ----------------- | --------------------------------------- | ----------------------------- |
| Before any output | 400 `content_policy_violation`          | 200, `stop_reason: "refusal"` |
| After some output | 200, `content_filter`                   | 200, `stop_reason: "refusal"` |

The spend log records such a 400 as a `failure` with the tokens the provider
reported. It has a cost only in the categories Anthropic bills before any output
(`bio`, `frontier_llm`, `reasoning_extraction`) and in unrecognized ones.

A refusal after some output remains a refusal, including on Bedrock
and native Messages routes. Chat Completions exposes it as `finish_reason: "content_filter"` plus `message.refusal` (`delta.refusal` when streaming).
With `litellm_compat`, a non-streaming refusal is under
`message.provider_specific_fields.refusal`. Responses exposes a refusal output
item and `incomplete_details.reason: "content_filter"`.

The router generates a public explanation from the recognized Anthropic
category (`cyber`, `bio`, `frontier_llm`, `reasoning_extraction`, or
`general_harms`). It does not forward arbitrary provider explanations,
unknown category strings, fallback credit tokens or private `stop_details`
extensions. For an absent or unknown category, the client receives an explicit
refusal with an unspecified reason. This describes the classifier decision,
not proof that the client's intended use violated a policy.

Refusals after some output keep HTTP 200, usage accounting and the existing routing/retry
behavior. Malformed native JSON or SSE is not relayed unfiltered. Text, tool
arguments and thinking blocks are not rewritten by this refusal policy.

## Responses API

The router supports the [OpenAI Responses API](../advanced/responses.md) with native provider integration for Anthropic, Comet API, Vertex AI, and AWS Bedrock.

```bash
curl -X POST http://localhost:8080/v1/responses \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "input": "Hello!"
  }'
```

### Streaming

```bash
curl -X POST http://localhost:8080/v1/responses \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "input": "Hello!",
    "stream": true
  }'
```

### WebSocket

Connect to `ws://localhost:8080/v1/responses` (with `Upgrade: websocket`) for persistent multi-turn sessions. See [Responses API — WebSocket](../advanced/responses.md#websocket-protocol) for the full protocol.

### Compact

```bash
curl -X POST http://localhost:8080/v1/responses/compact \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "input": "..."
  }'
```

### Using with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-your-master-key-here",
)

response = client.responses.create(
    model="claude-sonnet-4-20250514",
    input="Hello!",
)
print(response.output_text)
```

## Rerank

`POST /v1/rerank` (also `/rerank`) scores documents against a query. It is served by
OpenAI-compatible upstreams that have a rerank endpoint of their own, such as
[vLLM](../providers/vllm.md#rerank).

```bash
curl -X POST http://localhost:8080/v1/rerank \
  -H "Authorization: Bearer sk-your-master-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3",
    "query": "What is the capital of France?",
    "documents": ["The capital of Brazil is Brasilia.", "The capital of France is Paris."],
    "top_n": 1
  }'
```

```json
{
  "id": "score-bdda9165a524159e",
  "model": "bge-reranker-v2-m3",
  "usage": {"prompt_tokens": 37, "total_tokens": 37},
  "results": [
    {
      "index": 1,
      "document": {"text": "The capital of France is Paris.", "multi_modal": null},
      "relevance_score": 0.9999659061431885
    }
  ]
}
```

The request body is forwarded as sent and the reply comes back as the upstream wrote it; only
`model` is replaced on the way. `stream: true` is rejected with 400.

## Health Check

```bash
# JSON format
curl http://localhost:8080/health

# HTML dashboard
curl http://localhost:8080/vhealth
```

See [Health Endpoints](../monitoring/health.md) for details on the response format.

## Authentication

All API requests require the `Authorization` header with the master key:

```
Authorization: Bearer sk-your-master-key-here
```

Health endpoints (`/health`, `/vhealth`, `/metrics`) do not require authentication. If credential scopes are configured, unauthenticated health views only include unscoped credentials; pass an API key to see that key's scoped view.
