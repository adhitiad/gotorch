# GoTorch Performance Priority Crosswalk

> **Type:** Supplementary review aid; not a canonical task ledger.
> **Repository baseline inspected:** adhitiad/gotorch main at 4372b786676734d28fa5ab54f5412f430b826dad (2026-12-14; TASK_44 T44.0–T44.4 evidence complete, clean-tree CI green).
> **Purpose:** map the six stated performance priorities to existing task owners. TASK_46 and TASK_47 have since been assigned to separate MCP integration scopes and must not be repurposed for performance work.

## Decision

The earlier proposals for separate performance TASK_46/TASK_47 workstreams are superseded: these task numbers are now assigned to Safe Runtime MCP Tools and Runtime Observability & Monitoring MCP Integration, respectively. Their proposed performance scopes (tensor memory, incremental LLM/KV and fair/reproducible benchmarking) remain owned by TASK_44 T44.2–T44.4 and the earlier source tasks. TASK_48 is allocated as the proposed PyTorch-parity follow-up drafted from TASK_44 measured gaps (implementation awaits owner scope approval); it does not displace the TASK_46/TASK_47 MCP scopes.

## Priority mapping

| Priority | Existing owner | Remaining work / boundary | Status from inspected plans |
|---|---|---|---|
| P0 CPU Performance Engineering | TASK_28; TASK_44 T44.1–T44.2 | Compare Pure Go, SIMD and OpenBLAS separately against external optimized backends; verify dispatch/fallback; profile remaining bottlenecks; optimize only measured hotspots. | TASK_28 baseline completed; TASK_44 T44.0–T44.4 complete (clean-tree CI green), T44.5/T44.6 remain. |
| P0 Fair Competitive Benchmarking | TASK_12; TASK_37; TASK_43; TASK_44 T44.1/T44.4 | Reuse established harnesses and schemas; close clean-tree, optimized-backend and comparable-memory evidence gaps. No new benchmark framework. | Harness/evidence framework exists; clean optimized-backend qualification completed under TASK_44 T44.1/T44.4 (interim series plus clean-tree repeat at `4372b78`). |
| P0 Tensor Memory Optimization | TASK_4/TASK_15; .agent/rules/02-tensor-memory.md; TASK_30; TASK_44 T44.2 | Validate ownership/lifetime contracts and measure copies, staging, allocation, reuse and peak process memory. Reuse off-heap, mapped-storage and KV-block implementations. | Contracts/component implementations exist; end-to-end bottleneck audit and typed-staging optimization completed under TASK_44 T44.2. |
| P1 LLM Runtime Optimization | TASK_30; TASK_32; TASK_33; TASK_36; TASK_44 T44.3 | Do not rebuild incremental KV. Verify the exact pinned SafeTensors/SmolLM2 path uses incremental decode; separate load, prefill, TTFT and steady-state decode. | TASK_30 reports incremental generation/KV block integration for declared paths; TASK_44 T44.3 verified the pinned SafeTensors/SmolLM2 incremental path (bit-parity vs full-forward) and recorded the GGUF tied-embedding loader gap. |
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

1. [x] TASK_44 T44.0 completed 2026-12-14 (audit + retained W1 reproduction); no distinct unowned gap found.
2. [x] T44.1 and T44.2 executed for CPU/backend and memory/staging evidence.
3. [x] T44.3 executed only for exact pinned model paths that pass correctness; full-forward timing is not labelled as incremental decode.
4. [x] T44.4 completed (clean-tree reproducibility + native CI). [x] T44.5 documentation convergence completed. [x] T44.6 final per-workload decision recorded (behind PyTorch on every comparable workload; TASK_48 proposed).
5. Continue TASK_15–TASK_17 and TASK_31 in their own workstreams. CPU benchmark results do not close hardware or multi-host gates.
6. TASK_46 and TASK_47 are allocated to MCP integration and must not be reused for performance scope. TASK_48 (PyTorch parity) is drafted as the follow-up; start it only after owner approval, from its T48.0 baseline freeze.

## Authority and maintenance

This file is a navigation/review aid, not a second status ledger. TASK.md indexes canonical workstreams; each TASK_N.md owns its scope and status; RELEASE_CHECKPOINTS.md owns proposed version mapping. When facts change, update the owning canonical file first and refresh this summary. This document does not change P0–P28 completion counts, source checklists, code, APIs, version files, tags or release metadata.
