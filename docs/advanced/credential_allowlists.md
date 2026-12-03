# Credential allowlists for LiteLLM identities

An operator can restrict all models used by a LiteLLM key, team or organization to a set of direct credentials. In AIR's server configuration, assign an optional `routing_id` to each credential that will be selectable by this policy.

```yaml
credentials:
  - name: example-private-account
    routing_id: route-01
    type: openai
    base_url: https://example.com/v1
    api_key: os.environ/EXAMPLE_API_KEY
```

Assign IDs once to the credentials you intend to reference. Use `route-` followed by 1–12 digits. IDs must be unique in each AIR configuration and should consistently identify the same account across instances. Add the field to an existing credential entry when adapting a deployment.

In the server-managed LiteLLM metadata for the identity, place the IDs in `allowed_cred`.

```json
{
  "allowed_cred": ["route-01", "route-02"]
}
```

The metadata contains neutral IDs. The association with provider account names lives in server configuration. The routing policy is derived from the authenticated identity. The request body's metadata and headers are independent of that policy.

- An absent, empty or null list leaves that level unrestricted. Nonempty lists intersect across key, team and organization. Malformed values allow zero routes.
- An ID with no matching credential contributes no candidate. An empty effective set or a set with no candidate for a model fails without sending to another account. The policy covers existing and future models subject to existing model permissions.
- Priorities, weights, quotas, bans and organization credential deny rules apply to the permitted set. Sticky bindings, retries and WebSocket selections use the same restriction.
- Direct credentials can use a network `proxy_url`. A restricted request cannot use an AIR or generic proxy credential because the positive restriction is local to this router.
- Restricted identities cannot start asynchronous video jobs because those jobs use a global provider client outside the credential picker. Existing job access retains its existing ownership checks. Standalone non-model features use their own authorization.
- Health and trace keep their existing visibility rules. They do not filter named account diagnostics by `allowed_cred`.

Before setting these fields, deploy a compatible version to every ingress that accepts the affected key, team or organization. Protect `allowed_cred` on every LiteLLM and admin management API and database writer. Only operators may assign, replace or remove it. Preserve it when a customer replaces their ordinary metadata. Neutral IDs protect account names in metadata reads. Write protection is required to prevent a customer from removing an assigned restriction. Apply normal authentication cache invalidation or wait for expiry when editing a binding.

## Model-specific credential denials

To exclude particular routes without maintaining an allowlist for the entire
catalog, operators can set `air_route_denials` in the same server-managed metadata:

```json
{
  "air_route_denials": [
    {"models": ["public/model-a"], "credentials": ["provider-a", "provider-b"]},
    {"credentials": ["provider-c"]}
  ]
}
```

The first rule excludes two credentials only for model-a; the second excludes
provider-c for every model. Use exact public model names; accepted public aliases resolve to
their canonical names. Match the requested public name, not the organization's
internal mapping target: different public models sharing a target stay independent.
Omitted or null `models` means all models; an empty list is
invalid. Wildcards are not supported. An absent, null or empty policy changes
nothing; malformed rules fail before sending upstream, even on an unrelated model.
Matching denials union across organization, team and key. They never widen
`allowed_cred`, scopes, organization denies, quotas or bans.

Use existing `credentials[].name` values from the rendered AIR configuration,
just like the organization credential denylist. No `routing_id` assignment or
separate mapping is needed. Renaming a credential requires updating its rules;
an absent name matches no local credential. New models outside the rules remain
available. A matching rule
also excludes AIR and generic proxy credentials, as with `allowed_cred`; direct
credentials using `proxy_url` remain supported. First selection, sticky bindings,
retries and native Responses WebSocket turns share the exclusions. A matching
denial prevents starting asynchronous video jobs, whose global client cannot
enforce credential selection. Catalog, health and trace visibility is unchanged.

Protect `air_route_denials` on every metadata writer just like `allowed_cred`.
Credential names are visible to anyone who can read this metadata; use account
names, never API keys or other secrets. The existing `allowed_cred` field still
uses routing IDs and is unchanged.
Deploy support to every affected ingress before assigning rules. Existing narrow
allowlists must be explicitly migrated; adding a denial does not cancel them.
