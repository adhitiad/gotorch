# Testing and Benchmarking

## Test layers

- Unit tests: package semantics and edge cases.
- Property/fuzz tests: shape math, serialization, graph validation, parsers.
- Differential tests: optimized kernels against Pure Go reference.
- Integration tests: model training/inference and data pipeline.
- Concurrency tests: race, cancellation, shutdown, boundedness.
- Distributed tests: multi-process collectives, worker loss, timeout, recovery.

Run native fuzz targets with `go test ./src/<package> -run '^$' -fuzz '<Target>' -fuzztime <duration>`. The harnesses bound their own input size and avoid network and filesystem access. See [Security review: model and distributed boundaries](SECURITY_REVIEW.md) for the current target list.

Bounded stress and leak checks use the `stress` build tag and `GOTORCH_STRESS_ITERATIONS`; see [Stress and resource leak testing](STRESS_TESTING.md). Host metadata, benchmark commands and recorded results are in [Performance baselines](PERFORMANCE_BASELINES.md).

## Numerical validation

Use operation-specific absolute and relative tolerances. Account for floating-point reduction order and precision changes. Record determinism guarantees.

## Numerical tolerances

- **Float64 exact/near-exact**: untuk operasi deterministik sederhana pada float64, expected-value test dapat menggunakan perbandingan eksak atau toleransi ketat (`abs <= 1e-12` atau `abs <= 1e-10` sesuai operasi). Contoh: `src/compute/cpu_reference_test.go`, `src/optim/determinism_e2e_test.go`.
- **Gradcheck (finite difference)**: default `src/autograd/gradcheck.go` — float32: `step=1e-3, abs=1e-3, rel=1e-2`; float64: `step=1e-6, abs=1e-6, rel=1e-4`. Operasi dengan error numerik lebih besar harus mendeklarasikan `GradientCheckOptions` eksplisit dan alasan.
- **Float16/BFloat16/kuantisasi**: gunakan toleransi yang didokumentasikan per operasi/format; uji nilai expected dengan batas error yang jelas dan catat sumber error (pembulatan, akumulasi, format).
- **Reduksi/parallel/SIMD**: urutan reduksi dapat berubah; jangan mengasumsikan bit-identik kecuali kontrak menjaminnya. Dokumentasikan kapan bit-identik dijamin dan kapan hanya dalam toleransi.

## Benchmark dimensions

- Tensor shapes: small, medium, large, contiguous and non-contiguous.
- Dtypes and layouts.
- Worker counts and request concurrency.
- CPU features and BLAS thread configuration.
- Cold start versus steady state.
- Allocations, bytes/op, peak memory.
- GPU backend bounded transfer: `BenchmarkGPUTransferRoundTrip` under the opt-in build tag; see [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).
- Model size, batch size, precision, throughput, and scaling efficiency.

## Fair comparison

Record CPU model, OS, Go version, compiler flags, thread counts, model, batch, precision, warmup, repetitions, and baseline configuration. Never compare different workloads and call the result a framework speedup.

## Accelerator contract CI coverage

Accelerator contract tests run on every CI job matrix without requiring physical hardware or vendor SDKs:

- `go test -tags gotorch_tpu ./src/tpu` — TPU adapter discovery, registration, and capability contract.
- `go test -tags gotorch_npu ./src/npu` — NPU adapter discovery, registration, and capability contract.
- `go test -tags gotorch_gpu ./src/gpu` — GPU backend discovery, transfer, kernel, precision policy, and differential contract.
- `go test ./...` — CPU-only graph placement and fallback tests (placement_test.go) run on every platform.

These tests assert that adapters declare capabilities and coverage, that discovery returns declared reference devices (or an empty slice when no SDK is present), and that the compiler maps operations to the correct backend or falls back to Pure Go CPU. They are **hardware-free**: they pass on Windows, Linux AMD64, and Linux ARM64 runners with no TPU/NPU/GPU present.

### Optional hardware jobs

Real accelerator hardware jobs are optional and not part of the release gate. A hardware job would:

- Provision a TPU/NPU/GPU instance.
- Run the same contract tests against live hardware.
- Record parity evidence against the Pure Go reference.
- Publish results to CI artifacts.

If no hardware job is configured, the hardware-free contract tests remain the authoritative CI gate. No release is blocked by the absence of accelerator hardware. Recorded parity results and benchmark medians for each declared backend are in [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md).
