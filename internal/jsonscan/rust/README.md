# Rust backend for jsonscan

This Cargo crate is the native backend for `internal/jsonscan`. It
validates and indexes JSON, searches values, decodes strings and dynamic
values, and implements normalization and validated value replacement.
It also decodes supported flat Go structs. Go owns the public
API, manages the original byte slices, and handles `EditObjects` and its
callbacks, `RewriteTop`, `SpliceArray`, and `JoinArray` in both builds.
The public `Marshal` and `Unmarshal` adapters delegate unsupported inputs
and custom methods to `encoding/json`.

On x86-64, the parser skips plain string bytes in 16-byte SSE2 blocks. It
uses byte offsets and explicit frames, preserves raw JSON spellings, and
accepts nesting up to the Go scanner's 10,000-container limit. Array scans
use a 256-span local buffer on the Go side. Larger results are scanned
again into an exactly sized buffer.

Rust returns offsets or writes into caller-provided buffers. Each
exported Rust function catches unwinding panics and returns a distinct
status. Go converts that status into a panic in the calling goroutine.
The router's HTTP recovery can catch it in the handler goroutine.
Background streaming goroutines need recovery of their own.

## Build and test

Use Linux, Rust 1.88 or later, Go as specified in the root `go.mod`,
and a C toolchain for the same target. From the repository root:

```sh
make build
make test-pkg PKG=jsonscan
make docker-build
```

The standard build uses cgo to link the Rust archive into a static Linux
executable with Go DNS and user lookups. The Docker build compiles the
archive in a Rust stage for the image architecture. The Linux amd64 release
uses the Rust backend. The Linux arm64 release selects the Go backend with
`CGO_ENABLED=0`.

For direct `go` commands, first build the archive:

```sh
make jsonscan-rust
CGO_ENABLED=1 go test -a -run '^$' \
  -fuzz '^FuzzRustDecodeMatchesEncodingJSON$' -fuzztime=30s ./internal/jsonscan
```

Use Go's `-a` after rebuilding the archive because Go's build cache
does not track changes to the archive contents. The Make build and test targets already pass it.

For a pure Go build, use `CGO_ENABLED=0 go build ./cmd/server`.
The `jsonscan_go` build tag selects the Go backend when cgo is enabled.
Run its package tests with `go test -tags jsonscan_go ./internal/jsonscan`.

The [router benchmark results](https://github.com/MiXaiLL76/auto_ai_router/pull/580)
record the workload, toolchain, and replay settings. Use the same config,
dataset, and replay flags for each build. For total CPU time, measure the router
process as well as collecting Go pprof profiles. Go's allocation profiles
cover Go allocations.
