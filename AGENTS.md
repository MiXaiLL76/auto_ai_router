# AGENTS.md — Auto AI Router

Auto AI Router is a Go gateway for LLM APIs. It accepts OpenAI Chat Completions, Responses and Anthropic Messages, selects credentials, converts requests and responses, handles retries and streams, calculates charges, and writes spend data to LiteLLM PostgreSQL and Kafka.

Use [CONTRIBUTING.md](.github/CONTRIBUTING.md) and the [PR template](.github/PULL_REQUEST_TEMPLATE.md) for development and review requirements. Update this map when entry points move or request flow changes.

## Repository layout

| Path                                                                                                  | Purpose                                                                                                                 |
| ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| [cmd/server](cmd/server/)                                                                             | Wires dependencies, starts the HTTP server and background jobs, and registers optional video and Yandex Search handlers |
| [cmd/healthcheck](cmd/healthcheck/), [cmd/migrate](cmd/migrate/), [cmd/cycloreport](cmd/cycloreport/) | Docker healthcheck, video database migrations and cyclomatic complexity reporting                                       |
| [config.yaml.example](config.yaml.example), [internal/config](internal/config/)                       | Example configuration, Go schema, defaults and validation                                                               |
| [docs](docs/), [docs/refs](docs/refs/), [zensical.toml](zensical.toml)                                | Documentation, provider wire-format references and site navigation                                                      |
| [examples](examples/), [tests](tests/)                                                                | Client examples and Python end-to-end tests against a running router                                                    |
| [clickhouse](clickhouse/)                                                                             | Initial schema and migrations for spend analytics                                                                       |
| [Makefile](Makefile), [.github/workflows](.github/workflows/)                                         | Local commands and CI checks                                                                                            |

## Request flow

1. [cmd/server/main.go](cmd/server/main.go) loads configuration, assembles dependencies, registers the router and starts background jobs, including database configuration sync when enabled.
2. [internal/router/router.go](internal/router/router.go) normalizes legacy paths, checks HTTP methods and dispatches to handlers. This is the source for public routes and accepted methods. The active request limit is in [in_flight.go](internal/router/in_flight.go).
3. [proxy.go](internal/proxy/proxy.go) and [orchestrator.go](internal/proxy/orchestrator.go) handle caller authentication, request body and model selection, credential selection, upstream request construction and dispatch. Check direct provider and proxy/AIR branches when changing shared behavior.
4. [internal/config/config.go](internal/config/config.go) defines provider types. Use `CredentialConfig.EffectiveProviderType()` for the upstream protocol and `IsProxyLike()` for routing through another router. [internal/converter](internal/converter/) converts requests, responses and streams. Native Responses converters register through the [Responses registry](internal/converter/responses/registry.go).
5. [retry.go](internal/proxy/retry.go) and [resend.go](internal/proxy/resend.go) handle retries and fallback. [stream.go](internal/proxy/stream.go), [stream_simulated.go](internal/proxy/stream_simulated.go) and [response_writer.go](internal/proxy/response_writer.go) handle streams, final responses and response commitment. Responses also has entry points for [WebSocket](internal/proxy/proxy_websocket.go) and [compact](internal/proxy/proxy_compact.go).

## Critical code paths

| Area                                                          | Start here                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Credential selection, priority, weights, rate limits and bans | [balancer](internal/balancer/), [ratelimit](internal/ratelimit/), [fail2ban](internal/fail2ban/), [banreader](internal/banreader/), [accountevents](internal/accountevents/)                                                                                                                                            |
| Upstream error classification and retry policy                | [upstreamerror](internal/upstreamerror/), [retry.go](internal/proxy/retry.go), [httputil](internal/httputil/)                                                                                                                                                                                                           |
| Pricing, reservation and final charge                         | [models](internal/models/), [billing_price.go](internal/proxy/billing_price.go), [client_cost.go](internal/proxy/client_cost.go), [budget_enforcement.go](internal/proxy/budget_enforcement.go), [litellmdb/budget](internal/litellmdb/budget/)                                                                         |
| Usage and spend logging                                       | [usage_contract.go](internal/proxy/usage_contract.go), [proxy_kafka_log.go](internal/proxy/proxy_kafka_log.go), [kafkalog](internal/kafkalog/), [litellmdb/spendlog](internal/litellmdb/spendlog/)                                                                                                                      |
| Access policies and database configuration                    | [proxy/organization_policy.go](internal/proxy/organization_policy.go), [models/organization_policy_store.go](internal/models/organization_policy_store.go), [model_catalog_override.go](internal/models/model_catalog_override.go), [air_config.go](internal/litellmdb/queries/air_config.go), [scope](internal/scope/) |
| Moderation and outbound request content                       | [proxy/moderation.go](internal/proxy/moderation.go), [moderation](internal/moderation/), [converterutil](internal/converter/converterutil/)                                                                                                                                                                             |
| Responses storage and response compatibility                  | [responsestore](internal/responsestore/), [responsecompat](internal/responsecompat/), [response_compat.go](internal/proxy/response_compat.go)                                                                                                                                                                           |
| Observability                                                 | [monitoring](internal/monitoring/), [telemetry](internal/telemetry/), [logger](internal/logger/), [requestid](internal/requestid/)                                                                                                                                                                                      |

## Storage and events

- **PostgreSQL** stores LiteLLM keys, organization and budget records, and spend logs. See the [reference LiteLLM Prisma schema](internal/litellmdb/schema.prisma) and [router SQL queries](internal/litellmdb/queries/). Preserve compatibility with deployed schemas and reuse existing entities where they fit.
- **Redis / Valkey** provides shared runtime state, including [rate limits](internal/ratelimit/), [budget reservations](internal/litellmdb/budget/), [Responses state](internal/responsestore/) and [caches](internal/imagepolicycache/). Use the existing backend and key conventions. Check expiry, partial writes and local or hybrid fallback where supported.
- **Kafka** carries asynchronous [spend and telemetry events](internal/kafkalog/event.go). Reuse existing topics and event contracts where they fit, and check downstream consumers and [ClickHouse migrations](clickhouse/migrations/) when changing spend events.
- For a new table, key family or topic, explain why the existing entities cannot represent the data and its lifecycle. Document ownership, retention, migration and rollback. For writes across systems, define the source of truth and the behavior under partial failure or replay.

## Editing invariants

- Follow [Changing code other people depend on](.github/CONTRIBUTING.md#changing-code-other-people-depend-on) in critical paths. Do not edit an existing test's expectation, an invariant test or its list of exceptions to make a change pass. Report the conflict instead.
- Update `baseBody` and `baseProxyBody` through `setBaseBody` in `orchestrator.go`. Direct routes receive the upstream model name and proxy/AIR routes receive the original alias.
- Use [jsonscan](internal/jsonscan/) to project fields on common request paths. Reuse scan results for the same body version and refresh them after mutation. For fixtures that exercise escaped code points, follow adjacent tests using `realEscapes` and the `%u` marker.
- Advance round-robin counters only when returning an eligible candidate. Check `TokenUsage` for nil before reading fields. When changing retries, verify candidate selection, reservation and send order. For streaming changes, verify behavior before and after committing the response.
- Verify provider wire formats against SDK sources and `docs/refs`. Exercise public entry points where possible. See [test_helpers.go](internal/proxy/test_helpers.go) for a test proxy builder.
- For new configuration keys, update the schema, defaults, validation, example config and docs. For a new spend column, update the Kafka event and both the fresh-install ClickHouse schema and migration.

## Local checks

Get the Go version from [go.mod](go.mod) and tool versions from the [Makefile](Makefile) and [CI workflow](.github/workflows/lint.yml).

| Task                           | Command                                                                                 |
| ------------------------------ | --------------------------------------------------------------------------------------- |
| Build                          | `go build ./...` or `make build`                                                        |
| Run                            | `./auto_ai_router -config config.yaml` after `make build`                               |
| Focused tests                  | For example, `go test ./internal/proxy/ ./internal/router/`                             |
| Full Go suite                  | `go test ./...`                                                                         |
| Race detector                  | `make test-race`                                                                        |
| Format, vet and pre-commit     | `make format`                                                                           |
| Markdown and repository checks | `pre-commit run --all-files`                                                            |
| Lint                           | `make lint`. Install the pinned tool with `make install-lint`                           |
| Coverage                       | `make test-check-coverage` uses 80%. CI defines its own `MIN_COVERAGE`                  |
| Dependency vulnerability check | `make vuln`                                                                             |
| Local Kafka and ClickHouse     | `make kafka-up`                                                                         |
| End-to-end tests               | `pytest tests/` against a running router with `ROUTER_BASE_URL` and `ROUTER_MASTER_KEY` |

Keep local configuration, credentials and test artifacts out of commits. If a test fails, compare it with the base commit and record the command, platform and result in the PR.
