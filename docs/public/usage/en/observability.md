# observability guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/observability` · Language: English

## Summary

Stable correlation identifiers, payload-free lifecycle events, stable error
categories, and W3C trace-context propagation for runtime telemetry. The
package defines and validates contracts only; it opens no network
connection, reads no environment, and installs no global sink.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/observability
go test ./src/observability -count=1
```

## Contract

`Correlation` carries optional bounded identifiers — correlation, request,
session, tenant, model and model revision, workflow run, distributed run,
and worker — with the limits and trusted producers documented in
[Operability](../../guides/OPERABILITY.md). Empty fields mean the dimension
does not apply; a fully empty correlation is valid local operation.

`Event` has no free-text field, so prompts, documents, tool payloads,
secrets, and raw error text cannot be carried in it. Stages are a closed
set (`model.resolve`, `model.load`, `tokenize`, `prefill`, `decode`,
`retrieval`, `tool.execute`, `gateway.route`, `worker.rpc`,
`workflow.node`) with lifecycle values `start`, `finish`, `error`,
`cancelled`, `paused`, `skipped`.

`Classify` maps an error to a stable category with `errors.Is` over the
core sentinels; unclassified errors become `internal`, and error text is
never parsed. Package-specific sentinels are mapped onto the same closed
category set by their owning package.

Propagation uses only `X-Correlation-Id`, `X-Request-Id`, and W3C
`traceparent` (version 00). Tenant and worker identity are never accepted
from client headers. `tracestate` is not forwarded.

`Registry` is the optional in-process collector for typed counters,
gauges, and histograms. `RegisterDefaults` installs the standard catalog
for load, queues, prefill/decode, cache, memory, retrieval, tools,
gateway, worker RPC, and workflow. Series count is bounded by default
(1024), label values must belong to registered closed sets, and export is
optional: a nil exporter or nil registry is a no-op, and
`PrometheusExporter` writes only to an application-owned `io.Writer`.

`Tracer` records payload-free spans to a caller-installed `SpanRecorder`
(`MemoryRecorder` for bounded local inspection). Spans are wired at
gateway resolve/route, worker RPC client and server, model load,
tokenization, prefill/decode forward calls, retrieval, and tool
execution; a nil tracer starts no spans. Records carry stage timings,
outcome, stable error category, and context deadline — never content.

`Logger` converts events and spans to redacted structured records for a
`LogSink` (`JSONSink`, `SlogSink`, or bounded `AsyncSink`). Error text is
classified, never logged; sensitive fields become `[REDACTED]`; sink
failures and panics are counted, never propagated to the caller.

`CollectHealth` builds bounded snapshots with liveness, readiness,
degraded, and draining on separate axes, plus goroutine, file-descriptor,
mapping, cache, queue, session, and worker counts. `CaptureProfile`
writes opt-in CPU, heap, or goroutine profiles under explicit bounds.

`CollectMemoryProfile` correlates heap, resident set, mapped virtual
bytes, virtual size, KV-cache, and workspace with measured/estimated/
unavailable provenance per component. `MemorySampler` retains bounded
samples at a caller-chosen interval, and `SummarizeSpans` derives load
time, TTFT, and inter-token latency from span timestamps.

`EvaluateSLOs` and `AlertEvaluator` turn snapshots into SLO states and
pending/firing/resolved alert signals from deployment-owned thresholds.
`WebhookExporter` adds an optional JSON push path beside the Prometheus
text exporter; neither is mandatory.

The read-only MCP surface in `cmd/gotorch-mcp` (TASK_47) projects these
contracts for authorized callers: health snapshots from `CollectHealth`, a
bounded summary of the metrics that process actually records, caller-scoped
run and audit-event metadata, and evaluation of operator-declared SLOs
only. It adds no exporter or second telemetry store; see the
[`cmd/gotorch-mcp` usage page](cmd-gotorch-mcp.md) for the exact tools,
roles, windows, retention, and privacy boundaries.

## Verification

```bash
go test ./src/observability -count=1
```

## See also

- `inspect`, `gateway`, `distributed`, `workflow`
- [Operability](../../guides/OPERABILITY.md)
- [Public documentation index](../../README.md)
