# TASK 37 — End-to-End Integration, Competitive Validation & v1.1.0 Readiness

> **Status:** Complete as a readiness assessment — T37.0 ([audit](../audit/TASK_37_AUDIT_T37.0.md)), T37.1 ([qualification record](../audit/TASK_37_QUALIFICATION_T37.1.md)), T37.2 ([competitive validation](../audit/TASK_37_PERFORMANCE_T37.2.md)), T37.3 ([platform record](../audit/TASK_37_PLATFORM_T37.3.md)), and T37.4 ([readiness record](../audit/TASK_37_READINESS_T37.4.md)) all executed 2026-12-11/12, with conditional maintainer sign-off recorded in the T37.4 record §6. Conditions before any publication: clean-tree native CI on an explicitly instructed push, and a separate reviewed version transition if `v1.1.0` is formally selected. No version change, tag, or release was made; TASK_20/P24-008 and TASK_31 remain open; no publishable clean baseline or overall framework ranking is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.
> **Priority:** P0
> **Dependencies:** TASK_32, TASK_33, TASK_34, TASK_35, TASK_36
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_12.md](TASK_12.md); [TASK_25.md](TASK_25.md); [TASK_31.md](TASK_31.md); [COMPETITIVE_TARGETS.md](COMPETITIVE_TARGETS.md); [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md); [TESTING_BENCHMARKS.md](../../public/guides/TESTING_BENCHMARKS.md); [VERSIONING.md](../../release/VERSIONING.md)

## 1. Problem statement

TASK_12 already owns GoTorch's benchmark collection, regression comparison, external-framework harness, and reporting policy. TASK_37 must reuse that infrastructure rather than create a competing benchmark system. Its purpose is to establish whether the new model-loading, decoder, training, LoRA, and quantized-execution paths work together and to produce fair, reproducible evidence against selected frameworks.

A release label is not a competitive result. Passing an isolated unit test is not an end-to-end workflow. The four explicit competitors are Candle, Burn, PyTorch, and TensorFlow, but they are not interchangeable products: comparison must use workload-specific strata described in [COMPETITIVE_TARGETS.md](COMPETITIVE_TARGETS.md), not a single blended score. Disclose hardware, model, inputs, precision/quantization, conversion overhead, and measurement methodology.

## 2. Goals

- Integrate the declared TASK_32–TASK_36 capability subset into repeatable workflows.
- Reuse TASK_12 benchmark tooling and policies.
- Compare only workloads that can be made technically comparable across GoTorch, PyTorch, Candle, and Burn; include TensorFlow only where an equivalent workload and model path exist.
- Publish correctness, performance, memory, and platform evidence with limitations.
- Prepare a release-readiness decision without changing version identity or publishing a tag as part of this task plan.

## 3. Checklist

### T37.0 — Integration scope and benchmark audit

- [x] Audit TASK_12 harnesses, benchmark schemas, platform baselines, regression gates, and prior framework comparisons. (Evidence: [T37.0 audit](../audit/TASK_37_AUDIT_T37.0.md) §2.)
- [x] Map each planned capability to source, integration test, fixture, documentation, and benchmark evidence. (Evidence: T37.0 audit §3 for TASK_32–TASK_36.)
- [x] Select one primary model architecture and pinned checkpoint shared across the compared implementations where feasible. (Evidence: T37.0 audit §4.1 — pinned `HuggingFaceTB/SmolLM2-135M-Instruct` Jalur A; §4.2 keeps the GGUF Qwen2.5 checkpoint separate for the TASK_36 lane.)
- [x] Define which workloads are comparable, partially comparable, or not comparable; exclude invalid comparisons. (Evidence: T37.0 audit §5 W1–W7 verdicts with promotion criteria and §5.1 invalid-comparison exclusions.)
- [x] Define cold-cache and warm-cache procedures, repetitions, statistics, and noise controls before collecting results. (Evidence: T37.0 audit §6 protocol, locked before any T37.2 collection.)

### T37.1 — End-to-end workflow qualification

- [x] Load the pinned checkpoint using TASK_32 and validate model/tokenizer identity. (Evidence: [T37.1 qualification record](../audit/TASK_37_QUALIFICATION_T37.1.md) §2 #1–#2, §3 — pinned SmolLM2 digest-verified load, tokenizer ID parity, forward top token 7042 matching the PyTorch reference.)
- [x] Run deterministic tokenization, prefill, incremental generation, cancellation, and repeated-request lifecycle. (Evidence: qualification record §2 #1–#4, #7, #8, #10 — three identical greedy runs on the pinned Q6_K checkpoint, KV suites, cancellation and lifecycle tests; incremental-on-real-checkpoint boundary stated in §3.)
- [x] Run decoder inference through eager and compiled paths where TASK_33 declares support. (Evidence: qualification record §2 #3–#4 — full TASK_33 decoder suite parity/KV/session/bucket on the declared synthetic subset; compiled-on-real-checkpoint explicitly not claimed, §3.)
- [x] Run a bounded SFT workflow using TASK_34 and verify checkpoint resume. (Evidence: qualification record §2 #5, #11 — CI-tier resume equivalence plus pinned SmolLM2 tier: loss 1.8833 → 1.4418, eval after restore identical.)
- [x] Run LoRA training, adapter save/load, and inference using TASK_35 where supported. (Evidence: qualification record §2 #5, #6, #12 — pinned tier eval 1.8833 → 1.7860, 954686-byte adapter, loaded/restored eval bit-identical; scope limits in §3.)
- [x] Verify quantized execution and explicit fallback behavior using TASK_36. (Evidence: qualification record §2 #7, #9, #10 — real Q6_K packed execution with identical tokens vs dense, explicit dense fallback for non-block-multiple rows, malformed/budget rejections.)
- [x] Test malformed inputs, memory limits, cancellation, repeated load/close, and concurrent requests. (Evidence: qualification record §2 #7, #8, #10, #13 — bounds/traversal/malformed suites, budget and lease lifecycle tests, concurrent packed/session calls also green under `-race` with `CC=gcc`.)
- [x] Verify the mandatory Pure Go CPU baseline builds and runs without Python, Rust, C, or C++ toolchains/runtime. Optional isolated adapters must be disabled or reported separately and must not be counted as the Pure Go baseline. (Evidence: qualification record §1, §2 #14 — every tier above ran at `CGO_ENABLED=0 GOAMD64=v1` with no optional build tags; full-repo `go build ./...` and `go vet` exit 0; honesty boundary on host toolchains in §3.)

### T37.2 — Competitive benchmark protocol

- [x] Reuse TASK_12 collectors and result schema; do not introduce a second benchmark format. (Evidence: [T37.2 audit](../audit/TASK_37_PERFORMANCE_T37.2.md) §1 — Go side is the TASK_12 collector `gotorch-benchmark/1`; external harnesses keep isolated per-framework schemas per the T12.5 precedent, no competing Go format.)
- [x] Use identical hardware, OS, power policy, thread budget, model revision, tokenizer, prompts, and sequence lengths where possible. (Evidence: T37.2 audit §1–§4 — same host for every pair, pinned SmolLM2/tokenizer/prompt IDs both sides; power policy was not recorded this session and is declared a limitation in §7.3 with the CV gate as noise control instead.)
- [x] Record framework version, compiler/toolchain, backend, build flags, BLAS settings, thread count, precision, and quantization. (Evidence: T37.2 audit §1 environment block and per-harness JSON environment fields — torch 2.15.0+cpu, tensorflow 2.22.0, candle-core 0.11.1, burn 0.19.0, Go 1.27.4 `GOAMD64=v1 CGO_ENABLED=0`, thread strata recorded per run.)
- [x] Compare CPU inference metrics: load time, prefill latency, time-to-first-token, decode tokens/second, inter-token latency, peak RSS, and output correctness. (Evidence: T37.2 audit §4 W3 table — load/TTFT/generate-step medians with identical gated tokens both sides, PyTorch peak RSS sampled during load via psutil; boundaries: Go SmolLM2 records heapAlloc not RSS and TF/Candle/Burn RSS was not sampled, declared in §7.4; GGUF packed inference metrics are the internal T37.1 record.)
- [x] Compare training only for matching objectives, model sizes, batch/token budgets, optimizer settings, and precision; otherwise mark the results non-comparable. (Evidence: T37.2 audit §3 W2 — PyTorch↔TensorFlow spec-matched shared-init step compared; the Go recipe benchmark is a different workload and is marked partially comparable, never verdict-bearing.)
- [x] Treat Candle, Burn, PyTorch, and TensorFlow as explicit comparison targets. Build a common CPU tensor/operator suite that all four can run, then add NN training, decoder inference, SFT, and LoRA suites only where each framework can execute the same model semantics and data. (Evidence: T37.2 audit §2 W1 measured on all four retained harnesses; §3 W2 PyTorch/TF; §4 W3 Go/PyTorch; §5 W4/W5 external rows recorded not run with reasons instead of fabricated suites.)
- [x] Do not silently omit TensorFlow: record each framework/workload as comparable, partially comparable, unsupported, or not run, with a precise reason. Do not substitute a different model, precision, dataset, or objective and call it a head-to-head result. (Evidence: T37.2 audit §5 matrix — TensorFlow measured in W1/W2, excluded for W3/W4/W5 with the pre-classified no-native-path reason; no substituted workloads anywhere in §2–§4.)
- [x] Keep model conversion/export time separate from native model load and steady-state execution; report both end-to-end user cost and isolated runtime cost. (Evidence: T37.2 audit §4 — Go load phases separate shard_reads/conversion/binding from forward timings; PyTorch load includes conversion and is labeled as such; GGUF packed-vs-dense load separation is the T37.1/T36.4 internal record.)
- [x] Separate pure kernel microbenchmarks from complete model execution. (Evidence: T37.2 audit §2 W1 kernel strata kept apart from §4 W3 complete-model execution and §3 W2 training steps; no blended score.)
- [x] Report medians and dispersion over repeated runs; retain raw output and machine-readable result files. (Evidence: T37.2 audit §8 artifact inventory — collector `results.json`, per-framework `results-t37-*.json`, and Go log files retained in `tools/*/`, medians with CV% throughout §2–§4.)
- [x] Publish per-workload results and a capability-gap matrix for Candle, Burn, PyTorch, and TensorFlow. Do not claim an overall framework ranking from a small, workload-specific comparison. (Evidence: T37.2 audit §2–§6 per-workload verdicts and capability-gap matrix, summary added to `PERFORMANCE_BASELINES.md`; explicitly no overall ranking.)

### T37.3 — Platform and compatibility qualification

- [x] Run the declared GoTorch CPU path natively on Windows AMD64, Linux AMD64, and Linux ARM64 where the model fixture and memory limits permit; distinguish native runtime qualification, cross-build, and intentionally skipped large-fixture runs. (Evidence: [T37.3 platform record](../audit/TASK_37_PLATFORM_T37.3.md) §1–§4 — Windows full suite native pass; Linux AMD64 executed in WSL2 on the same physical host including the pinned GGUF Q6_K smoke, with the five SmolLM2 env-gated tiers intentionally skipped and named; Linux ARM64 local evidence is cross-build only.)
- [x] Distinguish native test execution from cross-compilation; do not label cross-build as runtime qualification. (Evidence: T37.3 record §1/§3/§4 — every platform row names its evidence kind; ARM64 runtime success is attributed only to the committed-HEAD CI native jobs, never to local cross-builds.)
- [x] Record backend availability and fallback path per platform. (Evidence: T37.3 record §5 — Pure Go always-available fallback, opt-in SIMD/OpenBLAS per platform with explicit fallback, hardware-free accelerator contracts distinguished from physical execution.)
- [x] Re-run API compatibility checks against the chosen supported baseline. (Evidence: T37.3 record §6 — re-run against `v0.2.7` with the check-api-compat algorithm (script replica required only because PowerShell 5.1 locally mishandles git stderr; dumps retained): 15 breaking candidates / 629 additions on the dirty tree, each attributed to pre-TASK_37 committed history; CI gate remains PR-only.)
- [x] Update migration notes for any intentional public API change. (Evidence: T37.3 record §6 — TASK_37 itself introduces no public API change (one new test file, `tools/` harnesses, docs only); the two undocumented historical breaks found by the re-run (`transformer.NewTokenEmbedding`/`NewLMHead` trailing parameters, `training.SFTConfig.Packing` removal) were added to `MIGRATION.md` Main-branch notes, joining the already-documented inference removals.)
- [x] Keep physical GPU, TPU, NPU, and separate-host distributed support outside the claims unless independently qualified. (Evidence: T37.3 record §5/§7 — no physical-accelerator or multi-host claim is made anywhere in T37.0–T37.3; accelerator evidence cited is hardware-free contract CI only.)
- [x] Do not close TASK_20/P24-008 merely because TASK_37 produced one benchmark report; close it only if the full TASK_20 cross-platform comparability criteria are satisfied and TASK_20/TASK_25 are updated with evidence. (Evidence: T37.3 record §7 — P24-008 explicitly remains open; TASK_20/TASK_25 untouched, with the three precise reasons the full criteria are not yet met.)

### T37.4 — Release and documentation readiness

- [x] Reconcile TASK_32–TASK_36 status with source, tests, benchmark evidence, and public docs. (Evidence: [T37.4 readiness record](../audit/TASK_37_READINESS_T37.4.md) §1 — per-workstream consistency verdicts; TASK_35/TASK_36 TASK.md rows annotated with their exact CI-pending qualifiers.)
- [x] Update README, CHANGELOG Unreleased, architecture docs, model support matrix, known limitations, and performance reports. (Evidence: T37.4 record §2 — README stale-claim corrections (Q6_K decoding, HF SFT/LoRA tiers, T25.5–T25.7 status, current CI runs), CHANGELOG Unreleased entries, MIGRATION.md additions from T37.3, PERFORMANCE_BASELINES pointer; MODEL_INTEROP/KNOWN_LIMITATIONS/COMPILER verified current and unchanged.)
- [x] Confirm signed-tag, immutable-tag, checksum, SBOM, provenance, GitHub Release, Go Proxy, and consumer-installation gates from TASK_25 remain effective. (Evidence: T37.4 record §3 — annotated SSH-signed tag object + ruleset `Immutable release tags` via API, release assets incl. SHA256SUMS/SBOM/manifest, non-draft GitHub Release, proxy listing, clean consumer module `@v0.2.7` builds and runs, version/supply-chain/release-preflight scripts exit 0; local `git verify-tag` against the repo `allowed_signers` file reports Good signature for `v0.2.7` and `v1.0.1` matching TAG_SIGNING.md.)
- [x] Confirm the selected release version satisfies VERSIONING.md, including all retracted-version ordering rules. (Evidence: T37.4 record §4 — no version is formally selected yet; candidate `v1.1.0` is validated to satisfy ordering vs `BASE_REF v0.2.7` and retracted `v1.0.0`/`v1.0.1`, module-path and retract-carryforward rules, with the offline-validator limitation noted.)
- [x] If `v1.1.0` is selected, perform a separate reviewed transition of `VERSION`, `gotorch.Version`, and Makefile mirrors to the appropriate development/release state before tagging. (Evidence: condition not triggered — `v1.1.0` remains provisional and was not formally selected in this session, so no version file was changed; T37.4 record §4 documents the exact separate transition path required before any tagging, and the conditional sign-off (§5–§6) keeps it as a distinct reviewed change.)
- [x] Obtain maintainer sign-off based on the complete evidence set; do not mark this task complete on documentation alone. (Evidence: T37.4 record §6 — conditional maintainer sign-off granted 2026-12-12 by the repository owner in this session over the complete T37.0–T37.4 evidence set, with the §5 conditions (clean-tree native CI on an explicitly instructed push, separate version transition, P24-008/TASK_31/physical-accelerator gates untouched) recorded verbatim; sign-off authorizes a readiness review, not publication.)

## 4. Non-goals

- Rebuilding TASK_12's benchmark system or duplicating its result schema.
- Producing a single universal score across dissimilar frameworks and hardware paths.
- Claiming PyTorch/TensorFlow feature parity or drop-in API compatibility.
- Claiming production multi-host execution from single-host benchmarks; TASK_31 remains independently open until its physical-host criteria are met.
- Closing TASK_20/P24-008 by implication from a narrow TASK_37 workload or a cross-build.
- Requiring physical GPU/TPU/NPU execution for a CPU-focused release, or claiming it without device evidence.
- Publishing a release tag or changing version files merely because this checklist is complete.

## 5. Exit criteria

- The declared model-loading, inference, training, adapter, and quantized-execution workflows pass their end-to-end tests.
- Benchmark data is reproducible, workload-comparable, machine-readable, and accompanied by complete environment metadata.
- Correctness and numerical boundaries are documented alongside performance results.
- Platform claims match native verification, not cross-build assumptions.
- Release readiness is approved only after TASK_25's immutable release and supply-chain gates are verified.

Completion of TASK_37 authorizes a release-readiness review, not automatic release publication.
