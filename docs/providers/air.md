# Auto AI Router

Use `type: air` when the upstream is another Auto AI Router instance.

It uses the same HTTP forwarding, `/health` discovery, dynamic model sync, and fallback behavior as `type: proxy`, but declares a narrower product contract: the remote endpoint is AIR, not a generic OpenAI-compatible API.

## Configuration

```yaml
credentials:
  - name: "backup_router"
    type: "air"
    base_url: "http://backup-router.local:8080"
    api_key: "sk-remote-master-key" # Optional
    rpm: 200
    tpm: 100000
    is_fallback: true
```

## Usage Contract

AIR responses carry their cached-audio usage contract in:

```http
Air-Usage-Audio-Tokens: include-cached
```

or:

```http
Air-Usage-Audio-Tokens: exclude-cached
```

Downstream AIR reads this header automatically and bills audio/cache correctly.

If this header is missing on a `type: air` credential, AIR uses the legacy AIR contract where provider-converted `audio_tokens` already excludes cached audio. Generic `type: proxy` credentials continue to use raw OpenAI-compatible semantics.

For one rolling-upgrade window, AIR sends and accepts both `Air-Proxy-Client` and the legacy `X-Aar-Proxy-Client` marker. The marker only enables internal response fields when the request also authenticates with the upstream router's master key. A marker supplied with an ordinary client key is ignored.

Roll out upstream routers first, then downstream routers. Mixed-version chains remain billable because the explicit `type: air` contract covers an older upstream that does not yet return `Air-Usage-Audio-Tokens`.

## Refusals before any output

For a Claude refusal before any output, an AIR called by another AIR (the marker plus the master key, as above) answers HTTP 200 with the refusal, its usage and:

```http
Air-Refusal-Before-Output: 1
```

The calling AIR bills by that usage, and answers its own client 400 `content_policy_violation` on `/v1/chat/completions` and `/v1/responses` (see [Classifier refusals](../getting-started/api.md#classifier-refusals)). Without the header (an older upstream) the client keeps getting HTTP 200. An upstream called with an ordinary key answers the 400 itself, and the calling router then sees no usage to bill.

The header is read on `type: proxy` credentials too, so that an AIR still configured as `proxy` keeps working. The router trusts it without checking the body: a generic upstream must not send it, or its HTTP 200 answers become 400 on those two endpoints.

## When to use `proxy`

Use `type: proxy` for generic OpenAI-compatible APIs that are not Auto AI Router instances.

Older `proxy_usage_format` configuration is no longer supported. Use `type: air` for Auto AI Router upstreams.
