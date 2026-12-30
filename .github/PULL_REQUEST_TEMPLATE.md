## Change

<!-- What changes and why? Link the issue or related PRs. If changes overlap, describe the merge order. -->

## Behavior and rollout

<!-- For affected paths only:
- API or wire contract before and after, including errors and stream events.
- Candidate selection, reserve and retry changes. Include expected billing amounts where applicable.
- Config defaults, startup and refresh behavior, rollout, rollback and monitoring.
- Redis keys, Lua, TTL, and the result of partial failure or repeated execution.
- New body passes or external calls, applicability checks and before/after benchmarks for common paths.
-->

## Effect on other contributors

<!-- For critical paths only:
- Open PRs that touch the same path, and the merge order.
- Existing tests whose expectations changed or that were removed, and why.
- Shared functions, fields or config keys that changed meaning, and how old callers are caught.
-->

## Verification

<!-- List commands and outcomes. Include the normal and affected failure scenarios, any main-branch baseline failures, and checks still pending. -->

<!-- For access, budgets, prices, Redis scripts or retry order changes, request an independent review of the applicable CONTRIBUTING scenarios before merge. -->
