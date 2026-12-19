# ADR-0025: C ABI v2 — float64, Broadcasting, and Graph Execution

- **Status:** Accepted
- **Date:** 2026-12-19
- **Decision owners:** GoTorch maintainers
- **Relation to ADR-0024:** expands the exported surface (ADR-0024 decision 2)
  and bumps the ABI major version. All other ADR-0024 decisions (build model,
  handles/ownership, error/panic model, thread safety, untrusted-input limits,
  evidence requirements) remain in force for v2.

## Context

ADR-0024 shipped a frozen v1 surface: float32 tensors, identical-shape
elementwise ops, rank-2 matmul, no graph execution. The v1 surface is
implemented, tested, and e2e-verified (Windows AMD64 with `zig cc`; Linux
AMD64 simulated under WSL2; the `cabi-export` CI job qualifies Linux runs),
but it has never been released or consumed externally — no compatibility
burden exists yet.

Roadmap follow-up requests three expansions: (1) float64 dtype support,
(2) broadcasting for elementwise ops, and (3) graph construction and
execution through the C ABI so host applications can run compiled graphs
without embedding Go.

Broadcasting changes the semantics of the v1 binary ops (`gotorch_add` and
kin currently reject non-identical shapes with `GT_ERR_SHAPE_MISMATCH`).
ADR-0024 decision 7 states that within major version 1, changes are additive
only and existing signatures and semantics never change; relaxing those ops
is therefore a major-version change requiring this superseding decision.

## Decision

1. **ABI v2 (`GT_ABI_VERSION` = 20000).** The v2 header is the first shipped
   surface definition. v1 function names are not carried over where dtype
   becomes explicit: all typed functions carry `_f32`/`_f64` suffixes
   (`gotorch_add_f32`, `gotorch_add_f64`, ...). Dtype-agnostic functions keep
   their names (`gotorch_tensor_free`, `gotorch_tensor_ndim/shape/size`,
   `gotorch_last_error`, `gotorch_abi_version`). Within major version 2 the
   same additive-only rule as ADR-0024 applies.
2. **float64.** Full tensor lifecycle (`gotorch_tensor_from_f64`,
   `gotorch_tensor_to_f64`) and the complete op set (add/sub/mul/div/relu/
   sigmoid/tanh elementwise, rank-2 matmul) at float64, executed on the Pure
   Go reference backend (documented float64 reference coverage; float16 and
   bfloat16 remain out of scope for v2).
3. **Broadcasting.** Binary elementwise ops follow the compute broadcast
   contract: right-aligned shapes, every dimension equal or one of them 1,
   output shape = broadcast result. Unary ops and matmul are unchanged
   (matmul stays strictly rank-2 with matching inner dimension). Shape
   incompatibility returns `GT_ERR_SHAPE_MISMATCH` exactly as v1 did for
   non-broadcastable shapes.
4. **Graph API.** A minimal but real construction/execution surface:
   - `gotorch_graph_new(name)` — graph handle (opaque `uint64`, same handle
     space and ownership rules as tensors).
   - `gotorch_graph_add_value(graph, dtype_code, dims, ndim)` — declares a
     value; producerless values are graph inputs bound at execute time.
   - `gotorch_graph_add_node(graph, op_code, in_values, n)` — appends one
     node from a closed op-code set (add, sub, mul, div, matmul, relu,
     sigmoid, tanh, exp, log, sqrt, sum, mean, output marker) and returns the
     node's single output value handle.
   - `gotorch_graph_execute(graph, in_values, in_tensors, n_in, out_values,
     out_handles, n_out)` — binds caller tensor handles to graph inputs
     (dtype and shape must match the declared value), runs the compiled
     graph, and returns each requested output value as a freshly allocated
     tensor handle owned by the caller.
   - `gotorch_graph_free(graph)` — closes executor/registry and invalidates
     the graph's value handles.
5. **Compile cache.** The first execute on a graph handle lowers the graph
   once (plan, registry, CPU executor) and caches it; later executes reuse it
   (steady-state). Any `add_value`/`add_node` mutation invalidates the cache;
   the next execute recompiles. Executes on one graph handle are serialized
   internally (the engine is not concurrency-safe per instance); distinct
   graphs are independent and may execute concurrently. v2 compiles at
   `MaxWorkers=1` and without memory-plan slot reuse (fresh allocation per
   execute) — both are documented performance follow-ups, not correctness
   gaps.
6. **Ownership and lifetime.** Unchanged from ADR-0024: the caller owns every
   buffer and every returned handle (free exactly once); execute copies no
   more than the reference semantics require (input tensors are borrowed for
   the duration of the synchronous call and must outlive it); output handles
   are new tensors owned by the caller; intermediate produced tensors are
   closed by the cabi layer after extraction. A value handle whose graph was
   freed returns `GT_ERR_INVALID_HANDLE`.
7. **Validation and limits.** Untrusted C input discipline extends to graphs:
   closed op-code set (unknown codes return `GT_ERR_INVALID_ARGUMENT`), node
   and value count bounds (`GT_MAX_GRAPH_NODES`/`GT_MAX_GRAPH_VALUES`), graph
   name length bound, existing element/rank bounds per tensor, dtype+shape
   match enforced when binding execute inputs, and every producerless value
   must be bound before execute. Execution errors return `GT_ERR_BACKEND`
   with the compiler/executor message in the last-error store. New error code
   `GT_ERR_DTYPE_MISMATCH` (-9) covers dtype mismatches (op dtype vs tensor,
   binding vs declared value).
8. **Evidence.** Same requirements as ADR-0024 decision 8, extended: Go
   differential tests per dtype (float64 scalar reference), broadcasting
   shape-rule tests, graph tests (construction, execute, cache invalidation,
   mutation, free, error paths, concurrency smoke), and an extended C e2e
   harness covering f64, broadcasting, and a small graph end-to-end. The
   existing `cabi-export` CI job validates v2 unchanged (same commands, same
   harness path); Windows AMD64 (`zig cc`) and Linux AMD64 (WSL2 gcc)
   simulation evidence are recorded next to the runs.

## Alternatives considered

- **Relax v1 ops in place (no major bump):** rejected — ADR-0024 decision 7
  freezes v1 semantics; broadcasting changes what `gotorch_add` does with
  previously rejected inputs.
- **Keep unsuffixed names as float32 defaults and add `_f64` variants:**
  rejected — asymmetric naming (one dtype implicit, one explicit) is a
  recurring FFI defect source; since v1 was never released, the clean
  dtype-explicit naming costs nothing.
- **Separate broadcast op functions (`gotorch_add_bcast`):** rejected —
  broadcasting is the compute contract's elementwise semantics; two op
  families would diverge and confuse.
- **Graph execution via serialized IR bytes instead of a construction API:**
  rejected for this surface — the ADR-0017 IR format already covers durable
  interchange; FFI consumers need live construction+execution with handle
  bindings, which the IR byte format does not express. (IR interchange stays
  the Go-level path.)
- **Exposing the full compiler op set via C op codes:** rejected — a closed,
  auditable subset (14 codes) keeps the ABI surface reviewable; growth is
  additive by new codes within major 2.

## Consequences

- The header, e2e harness, guides, and ADR-0024 surface references are
  superseded by v2; because v1 never shipped, no consumer migration exists.
- Graph execution brings the compiled path (plan cache, fused-free lowering,
  validation) to FFI consumers; per-execute cost is dominated by cached
  dispatch, and steady-state behavior matches the engine-level benchmarks.
- The closed op set excludes conv2d/softmax/layer_norm/transpose/reshape and
  attributes; adding them later is additive (new codes) within major 2.
- Graph v2 has no constants API (values bind at execute) and no parallel
  workers; both are documented follow-ups.

## Security impact

Graph construction is bounded (node/value/name limits) and every binding is
validated before execution; execute errors carry step context from the
compiler without exposing internals beyond the last-error message. No file,
network, or process access is added. The handle table remains mutex-guarded;
use-after-free of graphs, values, or tensors returns error codes, never
crashes.

## Compatibility and migration

- v1 was never released; v2 replaces it at first ship. Repositories inside
  the Go module keep using the Go APIs (unchanged).
- `gotorch_abi_version()` returns 20000; consumers that pinned 10000 must
  adopt the v2 header (suffix renames + graph additions).
- The `cabi-export` CI job and its commands are unchanged and validate v2.

## Validation evidence

Recorded next to each run in `docs/public/guides/POLYGLOT_INTEROPERABILITY.md`
and the extended `src/cabi/testdata/e2e/main.c` harness output. Recorded
2026-12-19: Go unit tests (15 tests covering f32/f64 lifecycle and
differentials against float64 scalar references, broadcast shape rules,
graph construction/execution/compile-cache/mutation/error paths, and
concurrency smoke; stress x20 clean) and the C e2e harness at 63 checks —
run on Windows AMD64 (DLL built with `go build -tags gotorch_cabi
-buildmode=c-shared` under `zig cc`, linked directly against the DLL) and on
the Linux AMD64 WSL2 simulation (c-shared build, harness compile/link, same
63-check e2e, and the zero-CGO `go build ./...` guard under gcc 15.2.0 and
Go 1.27.4 linux/amd64). The `cabi-export` CI job provides per-run Linux
qualification (AMD64 + ARM64): its first green run (workflow run
50551674417, 2026-12-19, commit 68ec993) completed both legs with every
step green, qualifying Linux AMD64 and ARM64. ARM64 was not simulated
locally; the CI leg is its qualification evidence.