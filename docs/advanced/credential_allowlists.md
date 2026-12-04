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

## Model-specific credential policies in server configuration

Use `key_credential_denials` to exclude accounts, or `key_credential_allowlists`
to allow only named accounts for selected models of one key. Both live in the
AIR server configuration managed by your infra:

```yaml
key_credential_denials:
  - key_hash: os.environ/CLIENT_KEY_HASH
    models: [public/model-a, public/model-b]
    credentials: [provider-a, provider-b]
key_credential_allowlists:
  - key_hash: os.environ/CLIENT_KEY_HASH
    models: [public/model-c, public/model-d]
    credentials: [provider-c, provider-d]
```

`CLIENT_KEY_HASH` contains the key's existing lowercase SHA-256 identifier from
LiteLLM's verification-token directory, not the API key itself. Supply it through
your normal secret/config injection. Matching uses the authenticated token hash;
renaming a key or replacing its metadata cannot change this policy. Key rotation
requires updating the binding. No LiteLLM metadata, client request fields or
credential routing IDs need to be configured for this feature.

The first rule excludes two accounts for model-a and model-b. The second permits
only provider-c and provider-d for model-c and model-d. Other models and keys keep
their normal routing. Use exact public model names; accepted public aliases resolve to
their canonical names. Match the requested public name, not the organization's
internal mapping target: different public models sharing a target stay independent.
Omitted or null `models` means all models; an empty list is
invalid. Wildcards are not supported. An absent, null or empty policy changes
nothing; invalid rules or an unset key hash fail configuration validation at startup.
Matching denials union; matching allowlists intersect. A denial wins over an
allowlist. Neither widens `allowed_cred`, scopes, organization denies, quotas or
bans. If no permitted account is available, the request fails without escaping
to the ordinary cascade. An unknown name grants no access. Keep the models list
explicit when a policy should affect only selected models.

Use existing `credentials[].name` values from the rendered AIR configuration,
just like the organization credential denylist. No `routing_id` assignment or
separate mapping is needed. Renaming a credential requires updating its rules;
an absent name matches no local credential. New models outside the rules remain
available. A matching rule
also excludes AIR and generic proxy credentials, as with `allowed_cred`; direct
credentials using `proxy_url` remain supported. First selection, sticky bindings,
retries and native Responses WebSocket turns share the exclusions. A matching
policy prevents starting asynchronous video jobs, whose global client cannot
enforce credential selection. Catalog, health and trace visibility is unchanged.

These rules are operator-owned server configuration, independent of all LiteLLM
metadata. Use credential names, never provider API keys. The existing `allowed_cred`
field still uses metadata and routing IDs and is unchanged.
Deploy support and the rules to every ingress accepting the affected key. Existing narrow
allowlists must be explicitly migrated; adding these rules does not cancel them.
