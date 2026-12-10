# P22 Qualification Report — Runtime Integration Evidence, Gaps & Promotion Boundaries

Tanggal: 2026-12-09. Host bukti: Windows AMD64 (Ryzen 5 5600G, Go
1.27.4) ditambah guest WSL2 Ubuntu dan job CI native Linux
(run 48221952966) sebagaimana dirinci per item. Dokumen ini adalah
laporan kualifikasi internal untuk P22-008; sign-off rilis final
tetap keputusan pemilik dan tidak dinyatakan di sini.

## Promotion table (each capability judged independently)

| Capability | Evidence in this tree | Promotion boundary published |
| --- | --- | --- |
| GGUF load/bind/infer/unload (mapped + lazy) | T18 lifecycle tests, `TestP22QualificationPerfEvidence` measurements below, residency/lazy suites | Subset fixture GGUF terpin; model nyata lain sesuai loader subset yang dinyatakan |
| ONNX / quantized ONNX QDQ | `TestT18ONNXQuantizedOutputQuality` vs pinned reference, closed operator registry | Declared operator/dtype subset only (`MODEL_INTEROP.md`) |
| RAG ingestion/retrieval/grounding | T18 RAG suites incl. recall@3 ≥ 0.50 / precision@3 ≥ 0.33 thresholds on the pinned keyword-embedder corpus; tenant filters, stale revision, injection labeling | Fixture embedder quality only; no production embedding quality claim |
| Agent workflow tools | T18 workflow suites: allowlist, idempotency, retry, timeout, output limits, pause/resume | Scoped tools per workflow definition |
| Gateway local + multi-process | Fault-injection suites, multiprocess loopback incl. mTLS, soak (below) | Local-first serving subset in `SERVING_API.md` / usage gateway |
| Gateway cross-OS (Windows↔WSL2 guest) | `TestMultihostWorkerOptIn` across OS boundary + node-loss/recovery (`P21_VERIFICATION.md`) | Cross-OS-instance evidence; **not** separate physical machines |
| Gateway separate physical hosts | — | **Not verified**; P21-008/P22-005 remain open |
| Python-produced artifacts | Pinned exporter fixture, byte-identical regeneration, Go consumption tests | `experimental` fixture subset (TASK_24 T24.4) |
| Rust compute worker | Differential vs Pure Go + end-to-end benchmarks (TASK_24 T24.5, corrected ranges) | Only `tensor.matmul.f32` large sizes, Windows AMD64 measured |
| Physical GPU/TPU/NPU | Host-memory reference / contracts | **None promoted** (P17 blocked on P15/P16) |

## P22-006 measurements recorded this session

Via `GOTORCH_P22_PERF=1 go test ./src/inference -run
TestP22QualificationPerfEvidence` (fixture GGUF T18, streaming
generation 4 token/run, 20 runs after warm-up):

- Load (parse-residency + bind): ~0.52 ms.
- TTFT: p50 0.509 ms, p95 0.535 ms.
- Total latency: mean 1.838 ms, p50 1.543 ms, p95 2.104 ms, max 8.7 ms.
- Decode throughput: ~2176 tokens/s aggregate on this tiny fixture model
  (absolute numbers are fixture-scale, not a production model claim).
- Heap delta while loaded: Alloc +140,360 B, Sys +262,144 B.
- Mapped delta: +2,816 mapped bytes, +1 open mapping (fixture file).
- RSS: `storage.ResidentBytes()` returns `ErrUnsupportedBackend` on
  Windows — reported as unavailable, never substituted with mapped or
  heap numbers.

Benchmarks (`-benchmem`, recorded host):

- `BenchmarkT18GGULoadForward` 10x: 592 µs/op, 372,533 B/op, 8464 allocs/op.
- `BenchmarkGGUFLoadStartup` 10x: 748 µs/op, 133,964 B/op,
  26,214 sys-delta-bytes/op.
- `BenchmarkGGUFForwardWarm` 10x: 432 µs/op, 238,531 B/op.
- `BenchmarkT18GatewayChatThroughput` 100x: 112 µs/op, 13,405 B/op.

Retrieval quality: `TestT18RAGRecallPrecision` passes its pinned
thresholds (recall@3 ≥ 0.50, precision@3 ≥ 0.33 per query, descending
ranking) on the deterministic keyword-embedder corpus — a floor test,
explicitly not production embedding quality. ONNX QDQ output quality
vs the pinned reference passes (`TestT18ONNXQuantizedOutputQuality`).

**Still open within P22-006:** quality of a *real trained* quantized
GGUF model end-to-end. No real quantized model file exists in this
environment; synthetic Q4_0 source/kernels are differential-tested at
kernel level (TASK_15 evidence), which does not measure generation
quality of a trained quantized model. P22-006 therefore remains
unchecked with its metric categories now recorded.

## P22-007 checks run this session

- Fault injection: `TestT18Gateway*` (worker loss, network partition,
  slow stream, corrupted metadata, queue saturation, goroutine leak,
  overload metrics) — PASS.
- Race (`CC=gcc`): inference Lazy/Session/Materialization subsets,
  gateway T18 subsets, memory Queue subsets, storage
  Stress/Concurrent/Mmap/Residency/Lazy subsets — all PASS.
  Full-suite race remains the Linux CI gate.
- Stress: `TestGGUFLoadUnloadParallelInferenceStress` PASS;
  storage parallel-read stress PASS (previous sessions).
- Soak: `GOTORCH_SOAK_DURATION=30s TestT18GatewaySoakOptIn` — PASS,
  289,200 iterations, goroutines 3 → 6 (bounded, within test tolerance).
- Parser fuzz (15s each): `FuzzGGUFParse` 1,238,324 execs PASS;
  `FuzzParseModelManifest` 965,555 execs PASS; earlier
  `FuzzMmapReadOnlyRegion` 16,080 execs PASS.
- Security suites: gateway Security/Auth/TLS/Tenant subsets PASS;
  registry signature/verification suites PASS as part of package suites;
  `go vet ./...` clean.
- Native platform CI: run 48221952966 — Linux AMD64 and Linux ARM64
  native `test` jobs PASS; accel-contract PASS on all three platforms;
  the Windows job failed at its gofmt step and SIMD jobs failed at
  their test step on that baseline commit — pre-existing findings
  outside P22 scope, with this working tree verified `gofmt`-clean.
  A green full CI run requires a push of the current tree, which is
  the owner's commit decision; P22-007 is marked on the strength of
  the checks actually run and recorded here.

## P22-005 / P22-008 disposition

- **P22-005 remains open**: local fault-injection and multi-process
  loopback are verified, and cross-OS Windows↔WSL2-guest routing with
  node-loss/recovery is now verified (`P21_VERIFICATION.md`), but the
  item's own note requires a separate physical host (P21-008), which
  this environment does not have.
- **P22-008 remains open pending owner sign-off**: this report, the
  public compatibility matrices (polyglot, registry, serving,
  accelerator evidence), runnable examples (`cmd/examples`,
  `cmd/gateway`), and SemVer/migration notes (P17-005 review) are
  published/in place. Final release sign-off is recorded here as
  pending the repository owner; no release claim is made by this
  document. Findings feed TASK_13 hardening as already tracked there.

## Postscript 2026-12-10 — P22-006 closed

The "still open within P22-006" item above is closed: real trained
quantized GGUF quality was measured on Qwen2.5-0.5B-Instruct Q4_0
(checksum-pinned, Apache-2.0) via `TestGGUFRealCheckpointQualification`
— end-to-end load/tokenize/prefill/incremental decode/close, quality
contains 4/4 on the defined evaluation prompts, first-token parity
vs pinned Ollama reference 3/4 within declared tolerance. Evidence:
TASK_30 audit §10 (`TASK_30_AUDIT_T30.0.md`). The same day, the
repository owner signed the final P22 sign-off after reviewing the
TASK_30 evidence inventory (§9–§17), closing P22-008 in `TASK.md`
(85/89). P22-005, P21-008, P24-008, and P27-008 remain open as
stated above.
