# Operability: diagnostics, structured logs, and runbooks

GoTorch is a library first: core packages emit no logs, open no network
connections for telemetry, and never require a hosted observability service.
Applications own logging (for example by injecting a `log/slog` logger, as
`app/serving` does) and own retention. This page defines the field contract,
the diagnostics surfaces maintainers and operators can rely on, and the
runbooks for the failures that matter.

## Structured log field contract

Log one structured event per operation boundary, never per element. Use
`log/slog` (or an equivalent structured encoder) in the application layer.

| Field | Meaning | Rules |
|---|---|---|
| `time`, `level`, `msg` | Emitted by the logger/handler | `msg` is a stable event name such as `http_request`, not a formatted sentence with values interpolated |
| `component` | Owning subsystem (`serving`, `distributed`, `data`, `compiler`) | Closed vocabulary per application; keep it short |
| `correlation_id` | End-to-end correlation for one logical operation | Validate with `inspect.ValidateCorrelationID`, generate with `inspect.NewCorrelationID`, propagate with `inspect.WithCorrelationID`/`inspect.CorrelationIDFromContext`. Maximum 128 bytes, no leading/trailing space, no control characters (log-injection guard) |
| `request_id` | HTTP request identifier | As generated/matched by the serving layer; same validation rules as `correlation_id` |
| `run_id`, `worker_id` | Distributed identity | From the distributed contracts; bounded identifiers, never message payloads |
| `duration_ms`, `status`, `bytes` | Measured outcome | Counts and durations only |
| `backend` | Execution backend actually selected | Name from diagnostics (for example `purego-reference`), never a guessed capability |
| `error_code` | Stable machine-readable outcome | Map with `errors.Is`/`errors.As` to the sentinel name at the boundary; do not log raw wrapped error strings that may embed paths or payloads |

Never log: tensor, weight, prompt, dataset-row, or request/response payloads;
file contents; credentials, tokens, private keys, or certificate material;
raw configuration values that can carry secrets; full filesystem paths when
they may embed user names or secrets (log a base name or a redacted form);
or distributed message payloads beyond identifiers and lengths. Error
messages from parsers are safe to summarize by sentinel and size class, not
by echoing the offending bytes.

Retention and redaction are deployment policy. Diagnostics snapshots (below)
contain only counts, byte sizes, booleans, and detected-environment metadata
by construction, so they are safe to retain with incident records. Verbose
debug logs should be short-lived; aggregated counts and durations can be kept
longer. Scrub `correlation_id`/request identifiers according to your own
privacy rules before sharing logs outside the operating team.

## Diagnostics surfaces

| Surface | What it answers | Payload-free? |
|---|---|---|
| `inspect.CollectDiagnostics` | One bounded snapshot: environment + optional scheduler stats + optional memory-pool stats, with an optional validated `correlation_id` | Yes — counts/bytes/bools and detected metadata only |
| `inspect.Environment` / `gotorch env` | Go/GoTorch version, platform support level, CPU features, memory totals, registered CPU backends with precedence, compatibility-matrix problems | Yes |
| `scheduler.Scheduler.Stats` | Workers, queue occupancy, submitted/completed/failed/panics/canceled counters | Yes |
| `memory.Pool.Stats` (and arena/workspace stats) | Active/allocated/cached/peak bytes and buffer/operation counters | Yes |
| `profiler` reports | Bounded execution-plan steps (op, backend, dtype, layout, shapes, byte estimates) with explicit truncation problems | Yes — shapes/counts, not values |
| Serving `GET /healthz`, `GET /readyz` | Process liveness and model readiness for `app/serving` | Yes |

```go
snap, err := inspect.CollectDiagnostics(inspect.DiagnosticsSources{
	Scheduler:     sched, // optional
	Pool:          pool,  // optional
	CorrelationID: inspect.CorrelationIDFromContext(ctx),
})
data, err := snap.JSON() // bounded by the fixed snapshot fields
```

## Runbooks

### Backend appears wrong or slow

1. Capture `inspect.Environment()` (or `gotorch env`) and read `backends`:
   confirm which backend is registered and its precedence. Selection is
   explicit — SIMD requires `GOEXPERIMENT=simd` at build time and OpenBLAS
   requires the `gotorch_blas` tag plus `GOTORCH_OPENBLAS_LIBRARY`.
2. Read the per-step `backend` names in a `profiler` report instead of
   guessing. The Pure Go reference path is always available; falling back to
   it is a supported configuration, not an error state.
3. Record Go version, OS/arch, `GOMAXPROCS`, and build tags with any report;
   benchmark numbers are host-specific (see `PERFORMANCE_BASELINES.md`).

### Memory pressure or OOM budget hits

1. Capture a diagnostics snapshot: compare `memory.peak_bytes` against
   `active_bytes`/`cached_bytes` and the pool's configured limits.
2. Check scheduler queue occupancy and `rejected` pool counter — sustained
   rejection means admission, not the allocator, is the constraint.
3. Reduce batch/queue/cache sizes at the composition root and re-measure;
   do not raise limits silently. Arena/workspace leaks show up as active
   handles that never release; snapshot again after the workload drains.

### Release or CI failure

1. Do not tag. The release gate in `RELEASE_ENGINEERING.md` requires the
   concluded native matrix for the exact commit.
2. Identify the failing job and step from the run record; a documentation,
   supply-chain, or platform failure blocks the tag the same way a test
   failure does.

### Suspected data corruption

1. Verify release artifacts with `SHA256SUMS` and the manifest commit; verify
   model/checkpoint digests with the format's own integrity checks.
2. A rejected versioned checkpoint (`ErrUnsupportedSerializationVersion`) is
   a migration event, not corruption: follow `MIGRATION.md`.
3. Preserve the artifact hash and the snapshot, not the artifact contents,
   in the incident record.

### Worker or distributed failure

1. Correlate by `run_id`/`worker_id` and message sequence numbers; distinguish
   worker failure from slow worker and partition before restarting anything.
2. Confirm the transport policy: production endpoints require the secure
   transport (mTLS + an explicit authenticator — a nil/no-op authenticator is
   rejected fail-closed); `AllowInsecure` is a loopback/local-test opt-in.
   See `SECURITY_REVIEW.md` for residual risks.

### Security incident

Report through the private channel in [community/SECURITY.md](../../../community/SECURITY.md);
never attach payloads, credentials, or exploit details to public issues.
Diagnostics snapshots and field-contract logs above are the safe evidence to
attach.

## Reliability test matrix

Resource-safety behavior is covered per package; this matrix is the map from
failure scenario to the tests that evidence it. Enumerate the live set with
`git grep "func Test" -- src/<pkg>` for the package in question.

| Scenario | Evidence (existing tests) |
|---|---|
| Goroutine/connection cleanup on shutdown | Scheduler close churn and distributed concurrent-shutdown stress tests (`-tags=stress`); TCP transport close/cancel tests |
| Memory, buffer, and cache cleanup | Memory pool/arena churn stress tests; pool stats assert zero active/cached bytes after close and release |
| Cancellation leaves clean state | Cancellation tests across scheduler, memory, data sources/loader, compiler execution, autograd backward, training loops, and inference generation (each asserts no partial outputs committed) |
| Partial failure / corrupted state | Atomic write paths (temp file + sync + rename) for training checkpoints, distributed checkpoints, dataset manifests, model registry, and hub downloads leave the previous artifact intact on failure; truncated/corrupt inputs are covered by the fuzz corpus per parser |
| Disk-full and OOM-budget paths | Bounded writers reject oversized output before touching the destination; memory pool rejects over-budget allocations (counted in `PoolStats.Rejected`); hub downloads stop at the byte limit and remove the partial file; scheduler queue-full submissions error instead of growing |
| Concurrent load/reload and registry access | Registry concurrent-access test; serving and inference tests exercise concurrent request handling and context cancellation at the composition layer for the existing safetensors decoder-only bundle subset. GGUF architecture assembly and full model execution are not yet claimed (see known limitations) and are not covered by this evidence |
| Training checkpoint and resume | Checkpoint save-with-manifest/resume, optimizer-resume equivalence, and recipe save/resume equivalence tests |
| Distributed worker recovery | Dead-worker recovery, recovery-policy, and shard-coordinator recovery tests; membership lifecycle rejects terminal-worker activation |
| Long-duration / native evidence | Weekly scheduled stress workflow (`stress.yml`, default 20,000 iterations, 30-minute timeout) on Windows AMD64, Linux AMD64, and Linux ARM64, plus Linux race tests in CI. Short local stress runs are smoke evidence only and never substitute for the scheduled native runs |

## Bounded defaults and override policy

Every long-running subsystem ships explicit bounded defaults. Overrides
happen only through the owning config struct at the application's
composition root — never through environment variables (the documented
exceptions are the opt-in OpenBLAS library path for the `gotorch_blas` build
and the `GOTORCH_STRESS_ITERATIONS` test knob) and never by mutating process
globals such as `GOMAXPROCS` (the scheduler reads it once for its default).

| Subsystem | Bounded default |
|---|---|
| Scheduler | Workers = `GOMAXPROCS` capped at `MaxWorkers`; queue = 4× workers; config validation rejects out-of-range values |
| Memory pool | `MaxCachedBytes` 64 MiB by default. Note the documented zero semantics: a zero `MaxCachedBytes`/`MaxTotalBytes` means that dimension is unlimited — set both explicitly for a hard budget |
| Distributed | Message 1 MiB, tensor 1M elements / 1 GiB, world size 64, collective timeout 60s, heartbeat 5s/15s (`DefaultResourceLimits`) |
| Hub fetch | Artifact 1 GiB, at most 3 retries, cache budget 4 GiB (`DefaultFetchPolicy`) |
| Inference batching | Batch 32, pending 1024 (`DefaultBatchConfig`) |
| Serving | Body 1 MiB, response 4 MiB, request timeout 30s when unset |
| Data manifests | File 1 MiB, 16,384 shards, 256 splits |

Zero-value semantics differ per type (in several configs zero means "use the
default", in `memory.PoolConfig` zero means "unlimited" for that dimension).
Read the field documentation before overriding; raising a limit raises the
blast radius of a hostile or buggy input with it.

See also [security review](SECURITY_REVIEW.md), [release engineering](RELEASE_ENGINEERING.md),
[known limitations](KNOWN_LIMITATIONS.md), and [testing and benchmarks](TESTING_BENCHMARKS.md).
