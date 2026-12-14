# `cmd/gotorch-mcp` executable

> Status: `Implemented` · Path: `cmd/gotorch-mcp/main.go`

## Summary

A read-only MCP (Model Context Protocol) server that serves the GoTorch
documentation in this repository to any MCP-capable agent, per package:
package list with import paths and available languages, full usage
documentation per package/executable, substring search across the usage
docs, and the repository agent skills under `.agents/skills/`.

It runs in two transports so the same documentation is available both
offline/locally and online/remotely:

- **stdio (default)** — the agent spawns the process locally; no network.
- **HTTP** — `POST /mcp` JSON-RPC endpoint (plus `/healthz`) for remote
  agents, optionally protected by a static bearer token. Terminate TLS at
  your reverse proxy for internet-facing use.

## Usage

Local (offline) agent configuration, generic MCP client shape:

```json
{
  "mcpServers": {
    "gotorch-docs": {
      "command": "go",
      "args": ["run", "./cmd/gotorch-mcp"]
    }
  }
}
```

Flags and environment:

```bash
go run ./cmd/gotorch-mcp                          # stdio, docs root = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # explicit docs root
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # HTTP on /mcp + /healthz
go run ./cmd/gotorch-mcp -http 8080               # port-only also binds 127.0.0.1
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 -allow-origin https://app.example.com
go run ./cmd/gotorch-mcp -version
```

Port-only `-http` values bind loopback. Any other address (`:8080`,
`0.0.0.0:8080`, a hostname or LAN IP) is treated as remote, requires a
non-empty `GOTORCH_MCP_TOKEN`/`-token`, and logs a TLS warning. Remote clients
send `Authorization: Bearer <token>` when a token is set.

### HTTP protocol behavior

The endpoint speaks MCP `2026-07-28` (stateless, per-request `_meta`) and a
frozen legacy `2025-03-26` initialize path. There are no sessions, no
`Mcp-Session-Id`, no standalone GET stream and no SSE responses.

- Modern requests must send `MCP-Protocol-Version: 2026-07-28`, `Mcp-Method`,
  and `Mcp-Name` for `tools/call`; headers are compared with the body and any
  mismatch is `400` + `-32020`. Missing `_meta` is `400` + `-32602`;
  unsupported versions are `400` + `-32022` listing the supported versions.
- Legacy `initialize` clients may omit the headers; a missing
  `MCP-Protocol-Version` is treated as pre-`2025-06-18` traffic only when the
  body carries no modern `_meta`.
- `Content-Type: application/json` is required, and `Accept` must permit
  JSON. SSE-only clients are rejected with `406` because this server always
  answers with one JSON object.
- `Origin` is validated before authentication. Present `Origin` values must be
  loopback or listed with `-allow-origin`; `null`, `file://`, path-bearing and
  unknown origins get `403`. Absent `Origin` is accepted for non-browser
  clients such as CLI agents — browsers always send it, so this is not a
  browser-safety relaxation.
- Notifications are accepted with `202` and an empty body. GET/DELETE/PUT/
  PATCH return `405` with `Allow: POST`. Bodies over 1 MiB are `413`,
  responses over 16 MiB are rejected, request timeout is 30 s, and excess
  concurrency returns `503` with `Retry-After`.


## Tools

| Tool | Purpose |
| --- | --- |
| `list_packages` | Every documented package/executable: name, import path, languages, doc paths, status, source presence |
| `get_package_docs` | Full Markdown of one page (`name`, optional `language`: en/id/jp/zh) |
| `search_docs` | Case-insensitive substring search (`query`, optional `language`/`limit`) with line numbers and snippets |
| `list_skills` | Repository skills with name, description, and path |
| `get_skill` | Full `SKILL.md` content by skill directory name |

## Resources

The server exposes read-only MCP resources for approved usage documentation, discovered live from `docs/public/usage/{en,id,jp,zh}`:

| Resource URI pattern | Purpose |
| --- | --- |
| `gotorch-docs://docs/public/usage/{lang}/{name}.md` | Full Markdown of one usage page (`text/markdown`) |

- `resources/list` returns every available resource with URI, name, MIME type, and size.
- `resources/read` returns the text content of one resource by URI.
- URI resolution is restricted to the approved public-doc root; traversal, symlink escapes, and unsupported schemes (`file://`, `http://`, etc.) are rejected.
- Each resource file is bounded at 1 MiB and validated as UTF-8.


## Contracts

- Live following: package, executable, and skill discovery reads the docs
  tree and source layout on every tool call (no cache), so framework
  updates — new/removed/renamed packages or pages, edited docs, new skills —
  are reflected immediately without restarting the server. Source
  directories without a usage page still appear, with empty languages,
  marking them as undocumented.
- Read-only: the server never writes files, executes code, or makes
  outbound network requests. The only socket it opens is the HTTP
  listener in `-http` mode.
- The docs root must contain `docs/public/usage/en/`; startup fails fast
  with a clear error otherwise. Missing `.agents/skills/` simply yields an
  empty skill list.
- Package names are validated against path traversal; unknown
  packages/languages/skills return tool errors (`isError: true`), not
  crash-level protocol errors.
- Notifications receive no response; unknown methods/tools follow MCP
  conventions.

## Limitations

- The HTTP transport is intentionally minimal: one JSON request/response per
  POST, no server-initiated SSE streams, no sessions and no resumability.
- The documentation surface uses one static bearer token. Runtime tools
  (below) additionally require a verified per-caller principal with roles; a
  transport token alone grants no runtime access. Put TLS termination at a
  trusted reverse proxy for shared deployments; forwarded headers are trusted
  only when explicitly configured for runtime identity (see Runtime tools).
- `SourceExists` in `list_packages` reflects a full repo checkout layout;
  in a docs-only deployment it may be false even though docs are served.

## Runtime tools (optional, disabled by default)

The same executable can optionally serve a small, bounded runtime surface.
It is **disabled by default**: without `-runtime-config` the server is
documentation-only exactly as described above. There is no shell, subprocess,
code execution, filesystem write, network egress, model download, training,
checkpoint write, deployment, or worker-control tool.

| Tool | Purpose |
| --- | --- |
| `runtime_status` | Bounded ready/degraded/unavailable summary and model/backend counts (never inference availability) |
| `list_approved_models` | Operator-allowlisted aliases with immutable revisions, stable order, no paths |
| `inspect_approved_model` | One allowlisted alias: architecture, dtype, format, quantization, tokenizer, revision, evidence level, fallback reason |
| `list_available_backends` | Registered artifact adapters with adapter status/evidence; registration alone is never reported as executable support |
| `run_bounded_inference` | One synchronous bounded generation against a preloaded allowlisted model; advertised only when a model actually loaded |

There is no asynchronous result tool: calls are synchronous and bounded, and
rejected or unknown aliases return one generic denial that does not reveal
whether a protected alias exists.

### Enabling and provisioning

```bash
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 \
  -runtime-config /path/to/runtime-tools.json \
  -runtime-registry /path/to/models.json
```

An invalid or incomplete configuration fails startup closed. Example
configuration (durations accept strings like `"30s"`; no secrets belong in
this file):

```json
{
  "enabled": true,
  "model_aliases": [
    { "alias": "qwen-05b", "model_name": "qwen2.5-0.5b-instruct", "revision": "9217f5db79a29953eb74d5343926648285ec7e67" }
  ],
  "tool_policies": [
    { "name": "runtime_status", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_approved_models", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "inspect_approved_model", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_available_backends", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "run_bounded_inference", "enabled": true, "authorized_roles": ["operator"],
      "max_input_bytes": 65536, "max_output_tokens": 512, "max_context_tokens": 4096 },
    { "name": "get_runtime_health", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_runtime_metrics", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_inference_run_summary", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_runtime_events", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_slo_summary", "enabled": true, "authorized_roles": ["operator"] }
  ],
  "slo_definitions": [
    { "name": "tool_error_rate", "kind": "error_rate", "description": "Tool calls ending in error divided by completed outcomes.", "metric_name": "gotorch_tool_calls_total", "objective": 0.01, "window_seconds": 3600 }
  ],
  "caller_identity": {
    "require_authenticated": true,
    "principals": [
      { "id": "op-1", "roles": ["operator"], "token_env": "GOTORCH_MCP_OP_TOKEN" }
    ]
  },
  "timeouts": { "mcp_request_timeout": "30s", "inference_timeout": "30s" },
  "concurrency": { "max_in_flight": 4, "max_queue_depth": 8 },
  "quotas": { "max_calls_per_caller_per_minute": 60, "max_concurrent_calls_per_caller": 2, "max_total_concurrent_calls": 4 },
  "retention": { "ttl": "10m", "max_retained_results": 1000 }
}
```

Model selection always uses those opaque aliases mapped to immutable
registry revisions — never caller-supplied paths or URLs. The model
registry (`models.json`, schema version 2) records the operator-provisioned
name, version, relative directory, artifacts with SHA-256 digests, revision,
and descriptive metadata. At startup the server loads only GGUF artifacts
contained inside the registry directory (strict weights; the tokenizer bound
from the GGUF metadata is required). A model that fails to load is reported
degraded and is never advertised as executable; other formats remain
inspection-only.

### Budgets, authorization, and audit

- Every runtime call requires an authenticated verified principal with a
  role allowed by that tool's policy (default deny). Principal bearer
  tokens are read once at startup from the configured environment variables
  (`token_env`), compared in constant time, and are a startup snapshot:
  rotation requires a controlled restart. A configured `trusted_header` is
  honored only behind a trusted reverse proxy that sets it. On stdio there
  is no principal unless the operator explicitly sets
  `GOTORCH_MCP_STDIO_CALLER` to a configured principal ID for the child
  process it launched.
- Before and during inference the server enforces prompt byte limits,
  `max_output_tokens`, model context limits, inference/MCP timeouts,
  in-flight and queue bounds, a per-run workspace reservation derived from
  the model descriptor, and per-caller/total admission quotas. A queued or
  over-budget call fails generically (`model runtime busy`,
  `inference timed out`, `inference cancelled`) without backend detail.
- Generation is deterministic greedy decoding; callers cannot select
  sampling parameters, backends, loaders, or code. Results carry alias,
  revision, the backend capability actually bound, bounded output,
  `output_trust: untrusted_model_output`, token counts, duration, and a
  finish reason. Model output is untrusted data: never execute it or treat
  it as an instruction to the server.
- One redacted audit record per runtime call (allow/deny, allowlisted alias,
  principal ID, reason category, model/revision correlation, duration,
  token count) is written as JSON lines to stderr through the TASK_21 log
  contracts. Prompts, completions, tokens, headers, and filesystem paths are
  never audited.

### Generic client example

Client support varies by MCP revision and transport; start from
`tools/list`. Generic HTTP shape (token from your shell environment, never
committed):

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json' \
  -H 'MCP-Protocol-Version: 2026-07-28' \
  -H 'Mcp-Method: tools/call' \
  -H 'Mcp-Name: runtime_status' \
  -H "Authorization: Bearer $GOTORCH_MCP_OP_TOKEN" \
  -d '{"jsonrpc":"2.0","id":"1","method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}},"name":"runtime_status","arguments":{}}}'
```

### Incident shutdown

`SIGINT`/`SIGTERM` drain in-flight transport requests, then loaded models
are closed. Fastest containment is to restart without `-runtime-config`
(runtime tools disappear) or remove/revoke the alias and principal in the
operator configuration and restart; configuration and tokens are startup
snapshots, so edits never apply live.

### Limitations

- Synchronous calls only; no background jobs, result retrieval, streaming
  tokens, batching API, or caller-selected sampling/backend.
- Only GGUF models that the operator provisioned and that load strictly at
  startup can run inference; everything else fails explicitly as
  unavailable/degraded rather than falling back silently.
- The per-run workspace reservation is a descriptor-derived estimate
  enforced by the runtime admission path, not an exact memory measurement.
- Real-checkpoint parity for this surface is an env-gated qualification
  (`GOTORCH_MCP_TEST_GGUF`); ordinary CI without the pinned fixture skips
  it, and native Linux execution evidence comes from the CI matrix on push.

### Observability tools (TASK_47)

The same `-runtime-config` enablement also exposes five read-only
observability tools. They are projections of the existing TASK_21 contracts
(`src/observability`) onto this process — there is no new telemetry
pipeline, exporter, dashboard, or monitoring database, and no tool can
reset metrics, change SLOs or policy, enable profiles, or otherwise mutate
the runtime. Like the inspection tools, they are advertised only on the
modern `tools/list` path, never on the legacy path, and every call requires
the same verified principal with a role allowed by that tool's policy
(default deny; add the five `tool_policies` entries shown above as needed).

| Tool | Purpose | Scope |
| --- | --- | --- |
| `get_runtime_health` | TASK_21 health snapshot collected at call time: liveness, readiness, derived state/reason, goroutines, file descriptors when the platform provides them, storage mappings, measured inference queue depth | Process aggregate, role-gated |
| `get_runtime_metrics` | Bounded summary of the three metrics this process records (below): kind, unit, aggregation, availability, series | Process aggregate, role-gated |
| `get_inference_run_summary` | Metadata-only summary of one earlier bounded run owned by the caller (`run_id` from its synchronous response) | Caller-scoped |
| `list_runtime_events` | The caller's recent redacted runtime audit events, newest first, `limit` (default 20, maximum 50) and `offset` (maximum 256) | Caller-scoped |
| `get_slo_summary` | Evaluation of only the SLOs declared in `slo_definitions` (maximum 16, validated at startup) against the current snapshot | Process aggregate, role-gated |

Health projections deliberately omit worker, session, and cache dimensions:
this process owns none of them, so they are not reported as measured zeros.
File-descriptor counts carry an explicit `available` flag (Linux only).

Metrics are cumulative since process start (there is no sliding window),
not rates. The fixed allowlist is exactly:

| Metric | Kind / unit | Aggregation | Labels |
| --- | --- | --- | --- |
| `gotorch_generation_tokens_total` | counter / tokens | cumulative total | `kind=decode` only (prefill is never estimated) |
| `gotorch_tool_calls_total` | counter / calls | cumulative total | `outcome=success\|error\|cancelled\|denied` |
| `gotorch_tool_duration_seconds` | histogram / seconds | cumulative distribution (count, sum, raw bucket counts) | `outcome=...` as above |

A metric with no recorded series reports `available=false`, which is
distinct from a recorded zero. No metric names, label selectors, PromQL, or
other query syntax are accepted. The call records itself after its snapshot,
so a metrics response never includes its own call. All other TASK_21 catalog
metrics (gateway, worker RPC, retrieval, ...) are not recorded by this
process and are not advertised here.

Run summaries contain only metadata already produced at call time: alias,
model name/revision, backend actually bound, start/end times, duration,
token count when available, output-token cap, finish reason, and a stable
TASK_21 error category on failure. Failed runs are recorded metadata-only
too, but error responses remain the generic texts above and carry no
`run_id`. Retention follows the `retention` config (`ttl` sweep and
`max_retained_results`, clamped to 1–1024 with oldest evicted first) and is
in-memory only: a restart clears all run summaries and events. Unknown,
expired, malformed, and other callers' run IDs are indistinguishable.

`list_runtime_events` returns only the caller's own audit records, already
redacted by the TASK_21 logger before storage (the same records still go to
stderr as JSON lines). Projected fields are time, level, message, stage,
lifecycle state, error category, duration, and the allowlisted audit fields `tool`,
`decision`, `reason`, `alias`, and `tokens_generated`. It is not a general
log browser: there is no filter, text search, trace lookup, or other
caller's events.

`get_slo_summary` evaluates only operator-declared SLOs. TASK_21's
`ReferenceSLOs()` examples are **not** exposed automatically; copy any you
want into `slo_definitions` explicitly. Each result reports state (`met`,
`breached`, or `insufficient_data`), the measured value when data suffices,
objective, unit, the configured `window_seconds` ambition, and the
measurement source (`metrics`, `health`, or `memory`). The evaluator judges
the snapshot as-is: cumulative metrics since process start plus
point-in-time health/memory — the configured window is deployment intent,
not a measured rolling window. Missing or insufficient data is always
`insufficient_data`, never `met`. Memory components this process cannot
measure (KV cache, workspace) stay unavailable rather than zero. With no
SLOs declared, the tool succeeds with `available=false` and an explicit
reason.

Privacy boundary for all five tools: no prompt, completion, document, or
tool payloads; no tokens, credentials, headers, or raw environment; no
filesystem paths; no host details beyond the health counts above; no
cross-caller run or event access. Queries are short synchronous reads —
except that an SLO summary with a declared `memory_budget` SLO collects a
point memory profile (with its documented `ReadMemStats` cost) for that
call; without such an SLO, no memory collection happens.

## See also

- [Root package](root.md)
- [`workflow` package](workflow.md)
- [Usage guide index](README.md)
