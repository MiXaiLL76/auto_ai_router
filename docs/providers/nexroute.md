# NexRoute

NexRoute is an OpenAI-compatible API endpoint. Configure it as a `proxy`
credential (see [Proxy](proxy.md)): no dedicated credential type is needed and
nothing in the router is specific to it. The base URL already includes `/v1`.

- Site and dashboard: https://nexroute.run
- Base URL: `https://nexroute.run/v1`
- Sign-up by e-mail; no phone, no identity check, no card.
- The API key is created in the dashboard.
- Live model catalog: https://nexroute.run/v1/models (answers without a key)

## Configuration

```yaml
credentials:
  - name: "nexroute"
    type: "proxy"
    base_url: "https://nexroute.run/v1"
    api_key: "os.environ/NEXROUTE_API_KEY"
```

## Endpoints

| Endpoint           | Path                         |
| ----------------- | --------------------------- |
| Chat Completions   | `/v1/chat/completions`       |
| Embeddings         | `/v1/embeddings`             |
| Transcription      | `/v1/audio/transcriptions`   |
| Image generation   | `/v1/images/generations`     |
| Speech synthesis   | `/v1/audio/speech`           |

## Required Fields

| Field        | Description                        |
| ----------- | --------------------------------- |
| `base_url`   | URL of the OpenAI-compatible API   |

## Optional Fields

| Field       | Description                                          |
| ---------- | --------------------------------------------------- |
| `api_key`   | The key from the NexRoute dashboard (Bearer token)   |

## Limits

| Limit                         | Value                                           |
| ---------------------------- | ---------------------------------------------- |
| Requests per second per key   | 3 without a top-up, 30 after the first top-up   |
| Free tier                     | 1 request per second per key                    |
| Minimum top-up                | $2, in USDT                                     |

## Free Tier

The free tier is permanent and resets at 00:00 UTC. It covers chat with the
`granite-4.0-h-micro` model and embeddings with `bge-base-en-v1.5`.

| Allowance        | Value    |
| --------------- | -------- |
| Tokens per day   | 100,000  |
| Requests per day | 200      |

The allowance is the same for every account right after e-mail sign-up: no
Telegram, phone or KYC is required. A linked Telegram account is optional, does
not change the quota and pays only a one-time $0.30 credit, usable for any
model. One request at a time; `max_tokens` above 2048 (or absent) is treated
as 2048 for free requests.

## Pricing

Prices are not listed here because they change; the current ones are in the
live catalog. Transcription with `whisper-large-v3-turbo` cost $0.000079 per
minute of audio on 2026-12-31 and is not part of the free tier; with
`whisper` it was $0.00018 per minute. Transcription is billed per second with
a 6-second minimum per request.

The full list of limits and the free-tier terms are published at
https://nexroute.run/docs#docs-9.
