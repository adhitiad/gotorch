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

## Telemetry taxonomy

`src/observability` defines the stable correlation model, lifecycle event
taxonomy, error categories, and trace propagation contract for the runtime.
This slice defines the taxonomy, trace propagation, the bounded metrics
contract, distributed tracing at the stage boundaries listed below, and
the redacted structured-log pipeline described below. Health/readiness
semantics (T21.4), profiling (T21.5), and SLO/vendor exporter adapters
(T21.6) are separate follow-ups and must not be described as available yet.

### Correlation identifiers

Every field is optional; empty means the dimension does not apply (for
example, no workflow run on a direct inference request). A fully empty
correlation and an empty trace context are valid and describe ordinary
local operation with no exporter or collector. `Correlation.PrimaryID`
falls back correlation ID → request ID → session ID for the single
`correlation_id` log field. Generated correlation IDs use the same 128-bit
hex format that `inspect.ValidateCorrelationID` accepts.

| Field | Bound | Set only by |
|---|---|---|
| `correlation_id` | 128 bytes | The operation's originator (application/gateway) |
| `request_id` | 128 bytes | Gateway/server request handling |
| `session_id` | 128 bytes | Session/routing owner |
| `tenant_id` | 128 bytes | A trusted authentication boundary — never an unauthenticated client header |
| `model_id`, `model_revision` | 128 bytes each | Model/worker descriptor owner |
| `workflow_run_id` | 256 bytes | Workflow engine (distinct from distributed run) |
| `distributed_run_id` | 256 bytes | Distributed identity contract |
| `worker_id` | 256 bytes | Worker directory/identity (`"local"` for the local executor) |
| `trace_id` / `span_id` / `parent_span_id` | 32 / 16 / 16 lower-case hex, never all-zero | Tracing instrumentation (T21.2) |

All identifier fields must be valid UTF-8 with no leading/trailing space and
no control characters (the existing log-injection guard), within the byte
bound above. Stricter producer rules stay in force and are not weakened:
for example gateway model/worker/session IDs are already restricted to
`[A-Za-z0-9._-]` by the gateway. Rejected values are never quoted in error
messages.

### Lifecycle stages and error categories

`observability.Event` is payload-free by construction: it has no free-text
field, so no prompt, completion, document, tool argument, secret, or raw
error text can be carried in it. The stage set is closed and versioned —
values are added as new constants, never renamed:

`model.resolve`, `model.load`, `tokenize`, `prefill`, `decode`,
`retrieval`, `tool.execute`, `gateway.route`, `worker.rpc`,
`workflow.node`, `kernel`, `transfer`, `response`.

Lifecycle values align with the existing workflow trace vocabulary: `start`,
`finish`, `error`, `cancelled`, `paused`, `skipped`. An `error` event must
carry a classified category other than `none`; other values must carry none.

Error categories are a closed, stable set (`none`, `invalid_argument`,
`invalid_state`, `unsupported`, `not_found`, `unauthorized`, `conflict`,
`resource_exhausted`, `cancelled`, `deadline_exceeded`, `unavailable`,
`internal`). `observability.Classify` maps errors with `errors.Is`
(precedence: cancelled, deadline, resource exhausted, unsupported, invalid
state, not found, conflict, invalid argument, then internal) over the core
sentinels in `errs`, `context`, and `memory`. Package-specific sentinels
(for example gateway worker-unauthorized or workflow tool-policy-denied)
are mapped onto the same closed set by the owning package during T21.2/T21.3
instrumentation; error text is never parsed for classification, and
unclassified errors fall back to `internal`.

### Metrics contract and bounded collection

`observability.Registry` is a local, in-process collector for typed
counters, gauges, and histograms. Definitions are validated at
registration: names use the `gotorch_` prefix, and histogram bucket bounds
are finite and strictly increasing. Label schemas are closed — every
series must supply exactly the registered labels with values from the
registered sets, and label names that denote correlation identifiers or
payload data (`tenant_id`, `request_id`, `model_id`, `prompt`, and similar)
cannot be registered at all. Correlation identifiers are therefore never
metric labels.

Collection is bounded by construction. A registry admits at most 1024
series and 256 definitions by default (composer-configured finite limits
within hard caps are validated); new series beyond the limit are rejected
with a resource-exhausted error while existing series keep updating.
Counters never decrease, gauges accept finite values, and histogram
observations must be finite and non-negative. Snapshots are sorted deep
copies, safe to retain and forward.

`DefaultDefinitions` provides the standard catalog for model load, queue
depth/wait/rejections, prefill and decode duration, generation tokens,
cache events/bytes, memory bytes and allocations (with heap, mapped, and
resident kept as distinct label values), retrieval requests/duration/hits,
tool calls, gateway requests, worker RPC, and workflow runs.

Export is optional. A nil exporter, a `NopExporter`, or a nil registry is a
successful no-op, and `Registry.Export` copies the snapshot before calling
the exporter without holding the registry lock. `PrometheusExporter`
writes the Prometheus text exposition format to an application-owned
`io.Writer`; core packages open no network connection for telemetry.

### Trace propagation and local/no-export behavior

Cross-process propagation is HTTP headers:
`X-Correlation-Id`, `X-Request-Id`, and the W3C `traceparent` header
(version 00, strict lower-case hex). `tracestate` is not forwarded.
Tenant, worker, model, and workflow identifiers are never accepted from
client headers; trusted internal components place them in the correlation
context after authentication/routing. The gateway's HTTP worker protocol
carries correlation and trace context in these headers in both
directions; custom `WorkerExecutor` implementations receive the traced
context and propagate it according to their own transport.

`observability.Tracer` starts child spans from the context trace and
records them to a caller-installed `SpanRecorder` when the span ends.
A record carries the stage, trace and correlation identifiers, start/end
times and measured duration, the outcome and stable error category
(packages map their own sentinels onto the same closed set with
`EndWithCategory`), and the context deadline when one exists, including
whether it was exceeded. There is no free-text field: prompt, document,
tool payload, and raw error text cannot be recorded. The bounded
`MemoryRecorder` keeps the most recent spans in-process for local
inspection; recording is local and explicit, never requires an external
tracing service, and the sampled flag is propagated for downstream
exporters without suppressing local recording.

Instrumented boundaries (each opt-in via a `Tracer` field on the owning
config or struct; nil means no span is started and behavior is unchanged):

- gateway model resolution and routing (`model.resolve`, `gateway.route`);
- worker RPC client and server (`worker.rpc`) — the server side extracts
  headers only after worker authentication, and malformed telemetry
  headers drop tracing for that request without failing it;
- model load (`model.load`) in the GGUF read-only loader, the GGUF model
  loader build step, and the text bundle loader;
- tokenization at the inference generation entry points (`tokenize`);
- prefill and decode per forward call in `generation.Generator`
  (chunked prefill chunks are individual prefill spans);
- one kernel execution per dispatch (`kernel`) when `compute.Registry.Tracer`
  is set — pre-validation context failures record no span;
- HTTP response production (`response`) and inbound request-body transfer
  (`transfer`) in the serving layer when `serving.Config.Tracer` is set;
  `transfer` covers payload crossing the service boundary, not host/device
  transfer, which does not exist on the CPU path;
- retrieval (`retrieval`) in `rag.Retriever`, or in `rag.RAGChain` when
  its tracer is set, which also carries the span context into the model
  call — configure one of the two, not both;
- tool execution (`tool.execute`) in `workflow.ToolRegistry.Invoke`.

There is no exporter, collector, environment lookup, or global sink in
core packages. The sampling decision belongs to the caller, child spans
inherit trace ID and sampling, and absence of a trace context simply means
tracing is inactive. A runnable propagation example is
`ExampleInjectPropagationHeaders` in `src/observability`.

### Structured logs, redaction, and async delivery

`observability.Logger` turns events and spans into `LogRecord` values and
forwards them to a caller-installed `LogSink`. The message field is a
stable event name (for example `gateway.route` or `model.load`), never a
formatted sentence. Severity follows one convention: client-caused
failures, cancellations, and pauses are `warn`; internal, resource, and
availability failures are `error`; ordinary lifecycle outcomes from
spans/events are `debug`, while completed operations that applications
choose to audit are logged at `info` explicitly. Error context is only
the stable `error_category` plus `has_error`: an attached Go error is
classified with `errors.Is` and then discarded, so raw error text (which
may embed paths, URLs, or payloads) is never written.

Redaction is default behavior in `RedactRecord`, applied by the logger
and again by every bundled sink, so directly emitted records are also
safe. Sensitive field keys (prompts, completions, documents, inputs,
outputs, passwords, tokens, authorization values, and similar) become
`[REDACTED]`; string values that look like credentials, exceed 128 bytes,
or contain control characters are replaced whole rather than truncated;
nested maps, slices, and byte payloads become the marker; filesystem
paths keep only their basename; URLs lose query and fragment. Invalid
records (free-text messages, unknown levels/stages, corrupt correlation)
are dropped and counted, never repaired by guessing.

`AsyncSink` delivers through a bounded queue (default policy drops the
newest record when full, so a slow sink never blocks inference) with
optional maximum queue age, delivery/failure/drop/expiry counters, and a
`Close` that drains the queue. Capacity zero or the `deliver_sync`
overflow policy falls back to synchronous delivery on the caller
goroutine — safe only for fast, non-blocking sinks. Sink errors and even
sink panics are counted and swallowed by the async path, and `Logger`
recovers panics from synchronous sinks: log failure must never crash or
stall model execution. `JSONSink` writes one redacted JSON object per
line to an application-owned writer, and `SlogSink` forwards the same
record to an application `*slog.Logger` with flat contract attributes.
Retention beyond the in-memory queue (files, rotation) belongs to the
application-owned writer, not to core packages.

### Health, readiness, and bounded snapshots

Health is reported on separate axes so a process can be alive but not
ready, ready but degraded, or draining while finishing in-flight work:
liveness (`alive`/`dead`), readiness (`ready`/`not_ready`), a degraded
flag for serving-while-impaired conditions (saturated queue, memory
pressure, some workers unavailable), and a draining flag for shutdown.
The derived snapshot state is one of `healthy`, `degraded`, `draining`,
`not_ready`, or `dead`, with a stable reason code.

On the gateway, `GET /healthz` is public and minimal (liveness status,
derived state, ready boolean — no counts). `GET /readyz` requires the
diagnostics scope in authenticated deployments and returns 200 when
ready (including degraded-but-serving) and 503 when not ready or
draining, with the derived state alongside the compatible
`ready`/`not_ready` status. `GET /diagnostics` (same scope) embeds the
full health snapshot. Snapshots are bounded and count-based: worker
state tallies rather than identities, at most 32 queues, active session
(affinity) count, goroutine count, file-descriptor count where the
platform exposes it (Linux `/proc/self/fd`; elsewhere explicitly
unavailable), storage mapping counters (mapped virtual bytes are not
resident memory), and cache bytes/capacity supplied by the owner.

Runtime profiles are expensive and opt-in. `POST /diagnostics/profile`
requires the separate `diagnostics:profile` scope in authenticated
deployments, accepts only CPU (at most 10 seconds at this endpoint) and
heap kinds there, caps the captured output (16 MiB), and answers with
`Cache-Control: no-store`. The library-level `CaptureProfile` additionally
supports goroutine stacks within its own bounds. Unauthenticated local
mode follows the same rule as the other diagnostic endpoints: protect
remote deployments with authentication and TLS.

### Memory and inference timing profiles

`CollectMemoryProfile` correlates one point sample of measured memory:
Go heap in use, process resident set, storage mapped virtual bytes,
process virtual size, KV-cache use, and workspace allocations. Every
component carries an explicit provenance — `measured`, `estimated`, or
`unavailable` (always with zero bytes) — and unavailable values are
never guessed. Mapped virtual bytes and resident set are reported as
separate components and are never summed or substituted for one
another: mapped pages are part of the resident set, not additional
physical memory. KV-cache and workspace values come from their owners
with their own provenance. Collection itself has a cost
(`runtime.ReadMemStats` plus a process-stat read), disclosed in every
profile; `MemorySampler` therefore only collects when the application
calls `Sample` or starts it with an explicit interval, and it retains a
bounded ring of recent profiles.

`SummarizeSpans` derives inference timings from recorded span
timestamps: per-stage count/average/maximum, model-load time, TTFT
(first tokenize/prefill start to first decode completion), and
inter-token gaps between successive decode starts. The gateway router
additionally reports measured queue wait and first-token averages per
worker, instantaneous worker utilization (`active/max_concurrent`),
and embed batcher statistics (batches, items, largest batch) in
diagnostics. All such values are labeled by their derivation; nothing
here estimates beyond the stated span boundaries.

### SLOs, alerts, and export paths

`ReferenceSLOs` documents starting-point objectives for gateway error
rate, average and bucket-resolution p95 latency, queue saturation,
worker availability, and resident-memory budget. These numbers are
examples for operators to adapt, not universal guarantees: meaningful
thresholds depend on the deployment's traffic, budgets, and the cost of
a breach. `EvaluateSLOs` evaluates definitions against the snapshots an
application already has (metrics registry snapshot, health snapshot,
memory profile), returning `met`, `breached`, or `insufficient_data`
when a source is absent. Local evaluation is point-in-time over the
supplied cumulative snapshot; windowed burn-rate alerting belongs to
the exporter's recording rules in the deployment's own monitoring
stack. Bucket p95 values are estimates at bucket resolution, and a p95
inside the overflow bucket is reported as breached with
`exceeds_scale` instead of a fabricated number.

`AlertEvaluator` turns evaluations into pending/firing/resolved
signals with per-rule warning/critical thresholds and a `For` duration,
raising each transition once. Rules are deployment configuration
validated against the direction of their SLO kind.

Export is always optional. Pull: `PrometheusExporter` writes the text
exposition format to an application-owned writer (for example a scrape
file target). Push: `WebhookExporter` POSTs the metrics snapshot as
JSON to an application-configured URL with an application-owned client
and headers, bounded by a payload cap (1 MiB default) — the only
network call in this path happens when the application invokes that
exporter. Example recording and alert expressions for a Prometheus
deployment (adapt thresholds locally):

```promql
histogram_quantile(0.95,
  sum by (le) (rate(gotorch_gateway_request_duration_seconds_bucket[5m])))
```

```yaml
# alert examples — starting points only, tune per deployment
- alert: GatewayQueueSaturated
  expr: gotorch_queue_depth >= 100
  for: 1m
```

### Retention guidance

Retention is bounded at the point of collection and owned downstream:

| Data | Default bound in core | Operator guidance |
|---|---|---|
| Metrics series | Registry lifetime, at most 1024 series / 256 definitions by default | Exporters and scrape targets own history; aggregate early, drop label dimensions rather than raising caps blindly |
| Spans | `MemoryRecorder` ring (256 by default); `SamplingSpanRecorder` can shed unsampled spans | Treat recorder contents as recent-debug data, not an archive; export promptly if needed for incidents |
| Logs | `AsyncSink` queue capacity and optional max queue age; expired entries are discarded | Rotate downstream files by time and size, scrub correlation/trace identifiers before sharing outside the operating team, keep verbose debug logs short-lived |
| Health snapshots | Point-in-time only, nothing stored by core | Alert history belongs to the monitoring stack, not the process |
| Profiles | Captured on demand only, `no-store` at the HTTP endpoint | Store captures with the incident record under the same access control as diagnostics, and delete when the incident closes |

The measured instrumentation overhead that motivates the async defaults
was verified during development: synchronous JSON logging costs
microseconds per record, while async enqueue and span creation are
sub-microsecond on the reference host used for that measurement.

## Diagnostics surfaces

| Surface | What it answers | Payload-free? |
|---|---|---|
| `inspect.CollectDiagnostics` | One bounded snapshot: environment + optional scheduler stats + optional memory-pool stats, with an optional validated `correlation_id` | Yes — counts/bytes/bools and detected metadata only |
| `inspect.Environment` / `gotorch env` | Go/GoTorch version, platform support level, CPU features, memory totals, registered CPU backends with precedence, compatibility-matrix problems | Yes |
| `scheduler.Scheduler.Stats` | Workers, queue occupancy, submitted/completed/failed/panics/canceled counters | Yes |
| `memory.Pool.Stats` (and arena/workspace stats) | Active/allocated/cached/peak bytes and buffer/operation counters | Yes |
| `profiler` reports | Bounded execution-plan steps (op, backend, dtype, layout, shapes, byte estimates) with explicit truncation problems | Yes — shapes/counts, not values |
| Serving `GET /healthz`, `GET /readyz` | Process liveness and model readiness for `app/serving` | Yes |
| Gateway `GET /healthz` (public), `GET /readyz`, `GET /diagnostics`, `POST /diagnostics/profile` | Liveness/readiness/degraded/draining state, bounded health snapshot, opt-in CPU/heap profiles | Yes — counts and derived state only |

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
