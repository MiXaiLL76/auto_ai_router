# Contributing to Auto AI Router

See the [repository map](../AGENTS.md) for entry points and local checks.

## Preparing a pull request

- Keep each PR focused on one outcome. Put changes to routing, retries, access, budgets or pricing in the title when they affect client behavior. If two changes must ship together, explain the dependency and show how each was verified.
- Coordinate shared changes early. If another PR touches the same request stage, config key, Redis key or billing path, link it and agree on merge order. Use a separate branch or worktree for independent work and keep unrelated edits out of the diff.
- Compare long-lived branches with `origin/main`. After integrating main, build and run the full suite. Renamed fields, changed defaults and reordered calls can break behavior even when Git merges cleanly.
- Use the [PR template](PULL_REQUEST_TEMPLATE.md). For contract changes, show representative input and output before and after, including error statuses and any affected SSE or WebSocket events. For operational changes, describe the default, rollout, rollback and how operators can tell which path is active.
- Changes to access policies, budgets, pricing, Redis scripts or retry order require approval from another contributor before merge. The reviewer confirms the applicable scenarios below and asks for missing evidence before approving.

## Changing code other people depend on

These rules apply to the paths listed under [Critical code paths](../AGENTS.md#critical-code-paths).

- Keep moves, renames and refactoring apart from behavior changes, in separate PRs. A reviewer cannot find a changed condition inside a moved block, and open branches cannot merge around it.
- Put new behavior in its own file and call it from `proxy.go`, `orchestrator.go`, `stream.go` or `stream_simulated.go`. Keep the change in those files to the call site.
- When a shared function, field or config key changes meaning, rename it or change its signature. A branch written against the old meaning then fails to compile instead of merging cleanly and misbehaving. Update every caller in the same PR.
- Treat an existing test as another contributor's contract. If a PR changes an expected value, deletes a test or skips it, name the test in the PR and explain why the old expectation was wrong or is no longer needed. Ask the author of that test to review when they are still active.
- Start a regression fix with a test that fails without the fix. Put a comment on it that says what broke, so the next person does not remove the condition as unnecessary.
- When another PR to the same critical path merges first, merge main into your branch, rerun the full suite and reread the combined diff of that path. An earlier approval does not cover code that changed after it.
- If main breaks after a merge, revert first and fix in a new PR.

### Invariants enforced by tests

| Invariant                                                                                                        | Test                                                                        |
| ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Only `recordBanSignal` reports results to the balancer                                                           | [ban_signal_source_test.go](../internal/proxy/ban_signal_source_test.go)    |
| Only `setBaseBody` assigns `baseBody` and `baseProxyBody`                                                        | [base_body_source_test.go](../internal/proxy/base_body_source_test.go)      |
| Every `SpendEvent` field has a ClickHouse column or is listed as not stored                                      | [clickhouse_schema_test.go](../internal/kafkalog/clickhouse_schema_test.go) |
| ClickHouse migration numbers do not repeat or skip, and the latest full table definition matches the init schema | [clickhouse_schema_test.go](../internal/kafkalog/clickhouse_schema_test.go) |

When one of these tests fails, change the code to fit it. Changing the test or extending its list of exceptions needs approval from another contributor. When a review finds the same mistake a second time, add a test for it here instead of another paragraph of guidance.

## Rules for critical paths

### Routing, retries and streaming

- When changing selection or retry order, document the sequence of candidate selection, request conversion, price and reservation checks, upstream send and response commitment. Check direct and proxy/AIR paths where applicable. Advance the round-robin position only when a candidate is returned.
- For candidate-specific failures, check whether another eligible candidate can serve the request within the existing retry limits. For terminal failures, document the status and reason. Cover authorization and capability filters, sticky routing, and fallback when changing those paths. If a continuation depends on provider state, test known, unknown and expired bindings and the behavior when the bound route is unavailable.
- Check timeouts and cancellation before the response is committed and after it starts. Test timeout before the first meaningful SSE event, including any preceding keepalives, and the intended retry or terminal status. Once output is committed, avoid replaying the request or duplicating events and spend. For WebSocket changes, verify the affected turn and what happens to later turns in the session.

See [request orchestration](../internal/proxy/orchestrator.go), [retry policy](../internal/proxy/retry.go) and [streaming](../internal/proxy/stream.go).

### PostgreSQL, Redis and Kafka

- Use the existing LiteLLM PostgreSQL tables for keys, organizations, budgets and spend. Check the [reference Prisma schema](../internal/litellmdb/schema.prisma) and the [SQL queries](../internal/litellmdb/queries/) before changing a query or adding storage. The deployed PostgreSQL schema determines compatibility. Check existing deployments when introducing a schema dependency.
- Use the existing Redis backends and key families for shared runtime state such as rate limits, budget reservations and caches. Keep ownership, expiration and failure behavior explicit. Verify the supported local or hybrid backend where the feature uses one.
- Use the existing [Kafka event contracts](../internal/kafkalog/event.go) for asynchronous spend and telemetry. When producer and consumer deployments can overlap, verify that each can handle the event versions it will encounter. Check the ClickHouse ingestion schema when spend fields change.
- Reuse an existing table, key family or event contract when it fits the data and its lifecycle. If a new table, key family or topic is needed, explain the gap in the PR and document ownership, retention, rollout or migration, and rollback. For changes that write to multiple systems, specify which system owns the data and what each partial failure or replay does.

### Budgets, pricing and spend

- Price each candidate with the same rules used for final billing. On retry, check the candidate's reserve before sending. If a candidate-specific top-up is denied, keep looking within the retry limit. Test a retry sequence where the second candidate is unaffordable and the third fits, and a separate case where the eligible pool is exhausted and the client gets HTTP 402.
- Document Redis keys, Lua scripts, TTLs, write order and compatibility during rollout. For multi-step reservations, check partial failure, cancellation, concurrent requests and repeated execution. Verify the resulting balances and ensure reconciliation accounts for successful writes exactly once.
- Use the selected route and billing configuration to interpret provider usage. Test similar usage payloads on two differently billed routes and assert final amounts. Check `TokenUsage` for nil before reading fields. For price schedules, use one request timestamp across retries and assert the resulting amount at a window boundary. When migrating prices, include a representative tariff file and its expected charge.
- For spend schema changes, check both PostgreSQL and Kafka when affected. A new Kafka spend column also needs a ClickHouse migration and an update to the fresh-install schema.
- A ClickHouse migration recreates `air.spend_logs_kafka` with its full column list, so two migrations written in parallel can remove each other's columns. The one that merges second takes the next number and copies the column list again from the init schema on main.

See [budget enforcement](../internal/proxy/budget_enforcement.go), [pricing schedules](../internal/models/price_schedule.go), [Kafka events](../internal/kafkalog/event.go) and [ClickHouse migrations](../clickhouse/migrations/).

### Access policies, configuration and external calls

- A new optional mode that changes cost, access or routing requires explicit opt-in. Document the default and validate mode values. Keep the last valid snapshot on a failed live refresh. Define what applies before the first valid load, including an unavailable DB. A startup or refresh failure must preserve access restrictions. Cover the first request, invalid refresh, missing versus empty allowlists, and policy deletion before and after restart.
- For configuration sourced from multiple places, document precedence and fallback. Expose unexpected fallbacks and refresh failures through a counter with bounded reasons. Keep request IDs, credential IDs and other unbounded identifiers out of metric labels. Describe the cost of a sync cycle as stored versions grow.
- Check whether a feature applies before making an external call. For moderation and media fetching, document which text, history or attachments leave the router, when they are sent, and what happens on timeout or cancellation.
- Add new config keys to the Go schema, defaults and validation, [example config](../config.yaml.example) and [documentation](../docs/). Add new docs pages to the [navigation](../zensical.toml).

See [startup wiring](../cmd/server/main.go), [organization policy store](../internal/models/organization_policy_store.go), [catalog overrides](../internal/models/model_catalog_override.go) and [moderation](../internal/proxy/moderation.go).

### Request bodies and provider compatibility

- Gate extra parsing, conversion and network calls on cheap applicability checks. Reuse an existing `jsonscan` index or projected fields for the same body. Use `ScanTop` / `Project` for reads and `ParseObject` / `Encode` for targeted edits. Rebuild dependent indexes and caches when the body changes. In `orchestrator.go`, update `baseBody` and `baseProxyBody` together through `setBaseBody` to preserve the direct model name and proxy alias.
- Explain any new full-body pass. For frequently used paths, compare time and allocations before and after under the same conditions. Include representative large bodies and a request that does not use the feature. When changing a JSON rewrite, compare with the previous full-decode behavior and use the existing equivalence tests and fuzz targets where applicable. Use the existing `realEscapes` helper and `%u` marker in fixtures that test escaped code points. For incremental stream parsing, check that work stays bounded as the buffered prefix grows.
- Verify wire formats against provider SDK source and [reference docs](../docs/refs/). Reuse provider or model capability profiles for model-specific behavior when a profile exists. Test any advertised capability through the public endpoint, including a supported route, an unsupported route and the resulting error or fallback.

## Verification

- Add tests alongside behavior changes. Exercise the normal entry point and the affected failure case. For shared paths, include an unaffected route or provider in the test matrix.
- Use the Go version in [go.mod](../go.mod). Run `go build ./...` and `go test ./...` for code changes. Run `make test-race` when changing shared state, worker lifecycles or concurrent request handling. Use `atomic.Bool` for simple shared flags, cancel per-attempt contexts promptly, and watch for shadowed variables in nested blocks.
- Run `make lint` with the pinned linter and `pre-commit run --all-files` for Markdown changes. The local coverage target in `make test-check-coverage` is 80%. The current CI threshold is defined in [lint.yml](workflows/lint.yml). Use `make vuln` for dependency vulnerability checks and `make kafka-up` for local spend pipeline verification when needed.
- Record the commands run and their results in the PR. If a check fails on main too, give the baseline commit and failure. If a check could not run, state the reason and the remaining verification.
