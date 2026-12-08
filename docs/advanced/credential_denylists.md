# Credential denylists in LiteLLM metadata

An operator can keep a LiteLLM key, team or organization off specific provider credentials
without taking those credentials out of service for everyone else. The names go in the
identity's own metadata; the router reads them at authentication and excludes the matching
credentials from routing.

```json
{
  "credential_denylist": ["cheapgpt-openai-key-1", "cometapi01"]
}
```

Unlike [`allowed_cred`](credential_allowlists.md), the values are the credentials' own
configured names rather than neutral routing IDs, so no `routing_id` has to be assigned to a
credential before it can be excluded. In exchange, account names are visible to anyone who can
read the metadata column — see [Protecting the field](#protecting-the-field).

## Where the field is read

The key's metadata, its team's metadata and its organization's metadata are all read, and the
three lists are unioned. An entry set at organization level therefore applies to every key of
that organization and cannot be lifted by a key that does not repeat it.

- An absent, empty or null list at a level contributes nothing.
- A malformed value (a number, an object) is treated as "configured but empty": the identity
  stays unrestricted. A denylist that failed closed would lock an identity out of every
  credential over one typo.
- Invalid individual entries are dropped and the well-formed rest are kept. A name must be
  nonempty, at most 256 bytes, valid UTF-8, free of control characters and without
  surrounding whitespace.

This is the opposite of `allowed_cred`, which fails closed on malformed input: an allowlist
that silently widened would hand out credentials the operator meant to withhold.

## How it combines with the other restrictions

| Restriction | Source | Effect |
|---|---|---|
| `credential_denylist` | key / team / org metadata | unions across levels, removes credentials |
| `credential_denylist` | `organization_policies` in AIR's config | unions with the metadata entries |
| `allowed_cred` | key / team / org metadata | intersects across levels, keeps only listed credentials |
| `Air-Credential-Denylist` header | a chained AIR peer (master key only) | unions with the above |

A credential must survive all of them. A denylist entry narrows an allowlist rather than
widening it: an identity listing `route-01` in `allowed_cred` and `account-b` in
`credential_denylist` ends up with neither if `route-01` resolves to `account-b`.

Priorities, weights, quotas, bans and sticky session bindings apply to whatever survives.
Retries and fallback selection use the same effective list, so an excluded credential is not
reached on a second attempt either.

A request whose every eligible credential for the model is excluded fails without contacting
a provider, rather than silently using one of them. An entry that names no configured
credential changes nothing.

## Protecting the field

The names are account identifiers, so the field must not be readable or writable by the
identity it restricts — otherwise a customer can drop their own restriction. This is enforced
outside AIR, in the LiteLLM management surface:

- Remove `metadata` from the responses of the key/user/team/organization read endpoints a
  customer can reach, or filter `credential_denylist` out of it.
- Reject writes that add, replace or remove `credential_denylist` from any endpoint a
  customer can reach, including key rotation flows that carry metadata forward. Only
  operators may set it.
- Preserve the field when a customer replaces their ordinary metadata: a metadata update that
  omits it must not erase it.

Without those guards the restriction is advisory. The `routing_id` scheme in
[credential_allowlists.md](credential_allowlists.md) exists precisely to avoid putting account
names in a customer-readable column; use it instead when that matters more than the setup
cost.

Authentication results are cached, so an edit takes effect after the normal cache expiry or
an explicit invalidation.

## Scope

The restriction covers model routing on this router: initial selection, retries, fallback and
WebSocket selections. It does not cover:

- asynchronous video jobs, which use a global provider client outside the credential picker;
- health and trace, which keep their own visibility rules for named account diagnostics;
- standalone non-model features, which use their own authorization.

When a request is served by a chained AIR peer, the effective denylist is forwarded to that
peer over the internal header, so the exclusion follows the request through the chain.
