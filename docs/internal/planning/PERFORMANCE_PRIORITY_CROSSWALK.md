# GoTorch Performance Priority Crosswalk

> **Type:** Supplementary review aid; not a canonical task ledger.
> **Repository baseline inspected:** adhitiad/gotorch main at a4a6bb3ad728f2a5999b8a271cc62ca1082e7660 (2026-12-13).
> **Purpose:** map the six stated performance priorities to existing task owners. TASK_46 and TASK_47 have since been assigned to separate MCP integration scopes and must not be repurposed for performance work.

## Decision

The earlier proposals for separate performance TASK_46/TASK_47 workstreams are superseded: these task numbers are now assigned to Safe Runtime MCP Tools and Runtime Observability & Monitoring MCP Integration, respectively. Their proposed performance scopes (tensor memory, incremental LLM/KV and fair/reproducible benchmarking) remain owned by TASK_44 T44.2–T44.4 and the earlier source tasks. TASK_48 remains unassigned. Execute TASK_44 T44.0 first; allocate TASK_48 only if that source/evidence audit proves a distinct, unowned problem with its own acceptance boundary.

## Priority mapping

| Priority | Existing owner | Remaining work / boundary | Status from inspected plans |
|---|---|---|---|
| P0 CPU Performance Engineering | TASK_28; TASK_44 T44.1–T44.2 | Compare Pure Go, SIMD and OpenBLAS separately against external optimized backends; verify dispatch/fallback; profile remaining bottlenecks; optimize only measured hotspots. | TASK_28 baseline completed; TASK_44 proposed, not started. |
| P0 Fair Competitive Benchmarking | TASK_12; TASK_37; TASK_43; TASK_44 T44.1/T44.4 | Reuse established harnesses and schemas; close clean-tree, optimized-backend and comparable-memory evidence gaps. No new benchmark framework. | Harness/evidence framework exists; clean optimized-backend qualification remains open under TASK_44. |
| P0 Tensor Memory Optimization | TASK_4/TASK_15; .agent/rules/02-tensor-memory.md; TASK_30; TASK_44 T44.2 | Validate ownership/lifetime contracts and measure copies, staging, allocation, reuse and peak process memory. Reuse off-heap, mapped-storage and KV-block implementations. | Contracts/component implementations exist; end-to-end bottleneck audit remains open under TASK_44. |
| P1 LLM Runtime Optimization | TASK_30; TASK_32; TASK_33; TASK_36; TASK_44 T44.3 | Do not rebuild incremental KV. Verify the exact pinned SafeTensors/SmolLM2 path uses incremental decode; separate load, prefill, TTFT and steady-state decode. | TASK_30 reports incremental generation/KV block integration for declared paths; TASK_44 must verify model-specific coverage. |
| P1 Hardware Acceleration | TASK_15–TASK_17 | Qualify physical device discovery, transfer, kernel execution, synchronization, numerical parity and hardware evidence. | Separate hardware track; no physical GPU execution claim is made by TASK_44. |
| P1 Distributed Qualification | TASK_31 | Provision and test at least two independently addressable physical hosts; verify transport, collectives, gateway/fleet recovery and failure behavior. | Loopback readiness is recorded; physical multi-host qualification remains open because a second controlled host was unavailable. |

## Evidence behind the mapping

- TASK_12 owns benchmark collection, CPU operator tests, LLM inference measurements, external-framework comparisons and regression policy.
- TASK_28 records completed CPU profiling and targeted kernel optimization. It does not prove every optional backend is competitive against external optimized paths.
- TASK_30 records incremental token generation, actual KV tensor blocks, cache ownership and bounded memory-budget handling for its declared inference paths. Do not generalize that evidence to every model loader/checkpoint.
- TASK_31 explicitly leaves independent-host qualification open; same-host and loopback results do not close it.
- TASK_32, TASK_33 and TASK_36 own checkpoint assembly, decoder compilation and the bounded GGUF Q6_K packed CPU path.
- TASK_37 and TASK_43 record comparative evidence and limitations, including Pure Go reference timing and model-inference caveats.
- TASK_44 covers optimized CPU comparison, memory/staging/dispatch measurement, model-path qualification and clean reproducibility.

## Execution order

1. Complete TASK_44 T44.0 and verify each gap against current source, tests and retained artifacts.
2. Execute T44.1 and T44.2 for CPU/backend and memory/staging evidence.
3. Execute T44.3 only for exact pinned model paths that pass correctness; do not label full-forward timing as incremental decode.
4. Execute T44.4–T44.6 for reproducibility, evidence, documentation and a per-workload readiness decision.
5. Continue TASK_15–TASK_17 and TASK_31 in their own workstreams. CPU benchmark results do not close hardware or multi-host gates.
6. TASK_46 and TASK_47 are allocated to MCP integration and must not be reused for performance scope. Consider TASK_48 or a later number only after T44.0 records a genuinely unowned, separately testable gap.

## Authority and maintenance

This file is a navigation/review aid, not a second status ledger. TASK.md indexes canonical workstreams; each TASK_N.md owns its scope and status; RELEASE_CHECKPOINTS.md owns proposed version mapping. When facts change, update the owning canonical file first and refresh this summary. This document does not change P0–P28 completion counts, source checklists, code, APIs, version files, tags or release metadata.
