# Credential allowlists and denylists in LiteLLM metadata

An operator can restrict which provider credentials a LiteLLM key, team or organization is
routed to, without taking those credentials out of service for everyone else. The names go in
the identity's own metadata; the router reads them at authentication and narrows credential
selection accordingly.

```json
{
  "credential_allowlist": ["premium-openai-account"],
  "credential_denylist": ["aggregator-01", "shared-provider-key-2"]
}
```

`credential_allowlist` names the only credentials the identity may use. `credential_denylist`
names credentials it must not use. Both are optional and independent; when both are set, the
denylist removes from what the allowlist permits.

Unlike [`allowed_cred`](credential_allowlists.md), the values are the credentials' own
configured names rather than neutral routing IDs, so no `routing_id` has to be assigned to a
credential before it can be named. In exchange, account names are visible to anyone who can
read the metadata column — see [Protecting the fields](#protecting-the-fields).

Names are matched case-insensitively, so `"Aggregator-01"` excludes a credential configured as
`aggregator-01` and vice versa. Entries are lowercased when read and resolved back to the
credential's own configured spelling before they reach the routing exclusion map, which is
keyed by the exact name.

Use `allowed_cred` instead of `credential_allowlist` when account names must not appear in
metadata: it carries neutral IDs and fails closed.

## Where the fields are read

The key's metadata, its team's metadata and its organization's metadata are all read. The two
fields combine across levels in opposite directions:

| Field                  | Across levels    | Because                                                                                                                            |
| ---------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `credential_denylist`  | **union**        | an exclusion set at organization level must apply to every key of that organization and cannot be lifted by a key that omits it    |
| `credential_allowlist` | **intersection** | a permission granted at one level must not be widened by another; a key cannot grant itself a credential its organization withheld |

For example, a key allowing `[a, b]` inside an organization allowing `[b, c]` ends up with
`b` only. Disjoint levels leave the identity permitted nothing, which fails the request rather
than silently widening it.

- An absent or null list at a level contributes nothing.
- An empty list is configured and names nothing: for the denylist that changes nothing, for the
  allowlist it permits no credential.
- A malformed value (a number, an object) is treated as "configured but names nothing", so the
  identity stays unrestricted for the denylist and permitted nothing for the allowlist. The
  router logs a warning naming the level, because a restriction that is silently absent is
  otherwise indistinguishable from one that is working. One bad entry inside a well-formed
  list is not malformed: it is dropped and the rest apply, with no warning.
- Invalid individual entries are dropped and the well-formed rest are kept. A name must be
  nonempty, at most 256 bytes, valid UTF-8, free of control characters and without surrounding
  whitespace.

A denylist fails open per entry on purpose: a denylist that failed closed would lock an
identity out of every credential over one typo. An allowlist that names nothing fails closed
for the same reason an allowlist that silently widened would hand out credentials the operator
meant to withhold. This is why `allowed_cred` — the neutral-ID allowlist — fails closed too.

## Per-identity allowlist and denylist overrides

The across-level rules above are safe defaults, but sometimes a team or key needs a
completely different list — a shorter denylist than its organization, or an allowlist
outside the parent's. An override field replaces the inherited lists instead of combining
with them:

```json
{
  "credential_allowlist_override": ["premium-openai-account"],
  "credential_denylist_override": ["aggregator-01"]
}
```

- The most specific level that sets an override wins: key over team over organization.
  The plain `credential_allowlist` / `credential_denylist` fields at any level are ignored
  for that identity once an override is set; without an override they combine as before
  (denylist union, allowlist intersection).
- Both fields are independent: overriding only the denylist keeps the inherited allowlist
  (and vice versa).
- An empty override list is configured and names nothing: an empty allowlist override
  permits nothing, an empty denylist override denies nothing.
- A malformed override is reported with a warning naming the level. For the allowlist it
  still wins and fails closed (permits nothing); for the denylist it is ignored, leaving
  the inherited denylist in force so a typo cannot silently lift parent exclusions.
- An override is still a metadata-level restriction: `allowed_cred`, the
  `organization_policies` denylist and the inbound `Air-Credential-Denylist` header still
  apply on top of it.

## Per-identity cascade overrides

Besides allowing or denying credentials, an identity's metadata can reorder the cascade
and change each credential's share for requests made through that identity:

```json
{
  "credential_priority": { "cheap-gateway": 10, "premium-openai": 200 },
  "credential_weight": { "cheap-gateway": 3 }
}
```

- `credential_priority` maps a credential name to its primary-cascade group: lower is
  tried first, `0` is the default group (credentials it does not name keep the router's
  own cascade — learned proxy tier, `models[].priority`, then the credential's
  `priority`). It applies to the primary pool and the retry cascade.
- `credential_weight` maps a credential name to its positive weighted round-robin
  share. It wins over the model-level weight, the credential's own `weight` and the
  default `1`.
- Both are read from the key's, team's and organization's metadata. Levels do **not**
  union: per credential, the most specific level that names it wins — key over team
  over organization — and a credential a level omits falls through to the next level
  and then to the router default. This is how an organization gets one cascade, a team
  inside it a different one, and a single key its own.
- Overrides are preferences, not restrictions: they never hide a credential. A
  credential named by an override is still selected whenever it is the one that can
  serve the request.
- Overrides do not apply to `is_fallback` credentials (pinned to the last group) or to
  proxy/AIR credentials' primary/retry grouping (their tier is learned from the
  upstream's `/health`); weights still apply to every credential.
- Names match credentials' configured names case-insensitively, values are integers
  (`priority >= 0`, `weight > 0`, at most `1_000_000` so the SWRR counters cannot
  overflow). Malformed values or entries are dropped with a warning naming the level, like
  the allow/denylist values: a number beyond `2^53` (where JSON-as-float64 has already
  lost precision), a conflicting pair of names differing only by case (neither entry is
  kept), and any out-of-range value all drop the entry and warn.

## How the fields combine with the other restrictions

| Restriction                      | Source                                  | Effect                                                  |
| -------------------------------- | --------------------------------------- | ------------------------------------------------------- |
| `credential_denylist`            | key / team / org metadata               | unions across levels, removes credentials               |
| `credential_allowlist`           | key / team / org metadata               | intersects across levels, keeps only listed credentials |
| `credential_denylist_override`   | key / team / org metadata               | replaces inherited denylist, most specific level wins   |
| `credential_allowlist_override`  | key / team / org metadata               | replaces inherited allowlist, most specific level wins  |
| `credential_denylist`            | `organization_policies` in AIR's config | unions with the metadata entries                        |
| `allowed_cred`                   | key / team / org metadata               | intersects across levels, keeps only listed routing IDs |
| `Air-Credential-Denylist` header | a chained AIR peer (master key only)    | unions with the above                                   |

A credential must survive all of them. A denylist entry narrows an allowlist rather than
widening it: an identity allowing `[a, b]` and denying `b` ends up with `a`.

Priorities, weights, quotas, bans and sticky session bindings apply to whatever survives.
Retries and fallback selection use the same effective list, so an excluded credential is not
reached on a second attempt either.

A request whose every eligible credential for the model is excluded fails without contacting a
provider, rather than silently using one of them. An entry that names no configured credential
changes nothing for the denylist; for the allowlist it leaves nothing permitted, which fails
the request.

A configured allowlist permits only named direct credentials on the current AIR router.
Routes through external proxies and AIR peers are ineligible, even if the proxy credential
is listed by name. A model served only through a peer is unavailable to that identity.

A denylist still follows the request through trusted AIR peers. Entries naming an external
proxy are enforced locally, while AIR peers that forward the denylist remain eligible.

## Protecting the fields

The names are account identifiers, so neither field may be readable or writable by the
identity it restricts — otherwise a customer can drop their own restriction. This is enforced
outside AIR, in the LiteLLM management surface:

- Remove `metadata` from the responses of the key/user/team/organization read endpoints a
  customer can reach, or filter `credential_allowlist` and `credential_denylist` out of it.
- Reject writes that add, replace or remove either field from any endpoint a customer can
  reach, including key rotation flows that carry metadata forward. Only operators may set them.
- Preserve both fields when a customer replaces their ordinary metadata: a metadata update that
  omits them must not erase them.

Without those guards the restriction is advisory. The `routing_id` scheme in
[credential_allowlists.md](credential_allowlists.md) exists precisely to avoid putting account
names in a customer-readable column; use it instead when that matters more than the setup
cost.

Authentication results are cached, so an edit takes effect after the normal cache expiry or an
explicit invalidation.

## Scope

The restriction covers model routing on this router: initial selection, retries, fallback and
WebSocket selections. It does not cover:

- asynchronous video jobs, which use a global provider client outside the credential picker;
- health and trace, which keep their own visibility rules for named account diagnostics;
- standalone non-model features, which use their own authorization.

When a request is served by a chained AIR peer, the effective denylist is forwarded to that
peer over the internal header, so the exclusion follows the request through the chain.
