# Known limitations

This page records limits that apply to the current module and its verification matrix. A more specific status in an API reference or compatibility matrix takes precedence over a general statement here.

## Release maturity

- The current version is `v0.2.7`. Exported APIs follow the [versioning and public API compatibility](API_STABILITY.md) policy.
- A design note, interface, configuration entry or registered capability name is not evidence of a runtime feature. Use the published compatibility matrices and runnable examples.
- `v0.2.7` and later follow SemVer with the module path `github.com/adhitiad/gotorch`. See [support policy](SUPPORT_POLICY.md).

## Compute and numerical behavior

- The core is CPU-only. GPU, CUDA, DirectML and vendor SDKs are not core dependencies.
- The optional GPU backend is an opt-in reference path with explicit device selection and bounded transfer; it does not execute kernels on a physical GPU, claim capability support or provide mixed precision execution. The reference kernel set runs scalar math on adapter-owned host byte buffers; see [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md). See [optional GPU backend](GPU_BACKEND.md).
- The optional TPU and NPU adapters are opt-in reference paths with explicit device selection and bounded transfer; they do not execute kernels, claim capability support or provide mixed precision execution. See [TPU adapter](TPU_ADAPTER.md) and [NPU adapter](NPU_ADAPTER.md).
- Pure Go kernels are the correctness reference. The Go 1.27 SIMD backend is experimental, opt-in with `GOEXPERIMENT=simd`, and covers only contiguous `float32`/`float64` add, subtract and multiply. Other operations, layouts and small workloads stay on the scalar path.
- The optional OpenBLAS adapter is compiled with `-tags=gotorch_blas` and requires an explicitly configured library path. It maps rank-2 `matmul` to CBLAS SGEMM/DGEMM. A separate `LAPACKDense` adapter provides `Solve`, `Cholesky` and `LeastSquares` through LAPACK (LP64 ABI) when the library exports the routines; SVD, eigen and QR remain Pure Go. An in-flight vendor call cannot be interrupted by `context.Context`.
- Floating-point reduction order may differ between kernels. Bitwise equality across backends is not promised; use the published operation tolerances.
- `float16` and `bfloat16` interchange preserves serialized bits. The Pure Go reference CPU backend computes them with float64 accumulation and one round-to-nearest-even store per output element; SIMD, OpenBLAS, autograd and NN layers support only `float32`/`float64`. Complex, float8 and string tensor dtypes have no compute path.
- Benchmark numbers describe the recorded host and build flags. They are not cross-machine guarantees; see [performance baselines](PERFORMANCE_BASELINES.md).

## Model and data interoperability

- ONNX support is limited to IR `7..10`, default-domain opset `7..22` and the operator table in [model interoperability](MODEL_INTEROP.md). Execution is limited to the closed executable registry (float elementwise/reduce/matmul subset plus QDQ `QuantizeLinear`/`DequantizeLinear` and the selected `DynamicQuantizeLinear`/`MatMulInteger`/`QLinearAdd` operators, int8/uint8 only). Control flow, custom domains, string, other quantization operators (for example `QLinearConv`, int4/uint4), and dynamic-shape graphs are rejected.
- Hugging Face support is the bounded experimental `llama`/`mistral`/`qwen2` subset: `config.json`/`generation_config.json` parsing, decoder-only Safetensors assembly (single-file and sharded) for the shared weight layout, and — for exactly one pinned real checkpoint (`HuggingFaceTB/SmolLM2-135M-Instruct` at revision `83212e1e…`, single-file BF16, tied embeddings) — an env-gated local qualification on Windows AMD64 covering digest-verified loading, exact tokenizer token-ID parity against the pinned `tokenizer.json`, and deterministic forward/greedy output compared with a PyTorch reference. That qualification does not extend to other architectures, models, checkpoint revisions, dtype targets, tokenizers, real sharded checkpoints, Linux/macOS execution of the real checkpoint, generation/KV paths, or training; `bert`/`gpt2` remain planned with no weight loading, and checkpoints declaring attention/MLP bias or interleaved/scaled RoPE variants are rejected rather than approximated. Parsing a config alone still does not load weights or prove executability.
- Safetensors loading (single-file and sharded) materializes named tensors by eager copy into a state dictionary; there is no lazy/mmap Safetensors path and no reader for `pytorch_model.bin`, `*.pt` or `*.ckpt`, and no Python export step is required or supported by this workflow.
- GGUF support is a bounded subset (versions `2..3`; `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` decodable): parsing, per-tensor decoding, decoder-only architecture assembly with tokenizer binding, forward execution, generation, and sequential batching exist for the declared `llama`/`mistral`/`qwen2` subset only (see [model interoperability](MODEL_INTEROP.md)). K-quant and IQ-family types have no decoder, generation uses an incremental KV-state forward for loader models (full-recompute only as fallback for custom `LoadedModel` implementations without KV state; evict-oldest is rejected; an opt-in block mode stores mirrored KV in lease-backed tensor blocks from `KVBlockAllocator` with bounded `MaxBlocks`/memory budget, but there is no paged-attention kernel — attention still materializes contiguous K/V — see TASK_30), batches have no padded batched kernel (scheduler batch execution is sequential by default with opt-in concurrent execution across independent streams, and the bundle `TextGenerator` serializes internally), and no blanket parity against external frameworks (llama.cpp, ONNX Runtime) is claimed — one real checkpoint (Qwen2.5-0.5B-Instruct Q4_0, checksum-pinned) is token-parity-qualified against Ollama/llama.cpp greedy outputs with documented prompts and tolerances (see MODEL_INTEROP and the TASK_30 audit), while eager F32 load/decode of real-size checkpoints is currently slow (measured ~106–140s load/bind and ~9s/token decode for the 0.5B fixture on the recorded host) and per-combination logit parity is not claimed — the signed-off compatibility manifest records each level separately per combination and platform. GPTQ (2/4/8-bit), AWQ GEMM (2/4/8-bit), and EXL2 (per-group 2/3/4/5/6/8-bit) each have a Pure Go weight dequantizer subset with per-linear binding, but no full quantized-checkpoint execution path is claimed yet; AWQ GEMV/GEMV-fast packings and unsupported widths/shapes are rejected explicitly. See [model interoperability](MODEL_INTEROP.md).
- There is no source-level compatibility with the PyTorch Python API (`torch.Tensor`, `torch.nn.Module`, `torch.autograd`, `torch.compile`, `torch.distributed`) and no embedded-Python/LibTorch runtime binding in core. Migration is artifact conversion plus manual API translation; see the Python API and runtime boundary in [model interoperability](MODEL_INTEROP.md).
- Native container digests detect corruption; they are not authentication or signatures. All external model files remain untrusted and are bounded before allocation.
- Compatibility manifests and parity fixtures record format mapping. They do not promote an `experimental` mapping to `supported`.
- Checkpoint files use a versioned schema. Unknown versions are rejected with `errs.ErrUnsupportedSerializationVersion`; migration rules are in [upgrade and migration notes](MIGRATION.md).
- `app/serving` is a transport and lifecycle boundary only. It does not load models, tokenize prompts, execute generation or implement OpenAI-compatible chat completions. Model metadata and readiness are process-global, and the bundled rate limiter is global rather than per client; see [serving API contract](SERVING_API.md).

## Distributed execution

- Core local tensor operations do not open network connections. Distributed behavior exists only when an application wires a transport and world membership.
- The bundled collective engines are deterministic single-process simulations. Multi-process ordering, retry and recovery are deployment responsibilities.
- Authentication is an interface contract. The no-op authenticator and in-memory transport are for local tests only; a real deployment must supply authenticated transport before exposing a worker endpoint. The secure TCP transport rejects a nil or no-op authenticator fail-closed; plaintext/no-op paths require the explicit `AllowInsecure` opt-in.
- A graph identifier is process-local and is not a content hash. Cross-process identity must come from an application-owned versioned artifact.
- See [distributed computing](DISTRIBUTED.md) and the [security review](SECURITY_REVIEW.md).

## Platform and tooling

- Windows AMD64 is the primary target. Linux AMD64 and Linux ARM64 are compatibility targets verified on native runners. Other platforms are not covered by the release matrix.
- Local cross-compilation is a build check, not a substitute for native tests.
- Race tests require cgo and run on Linux runners; the Windows verification job records an explicit skip.
- The CLI and extension contracts are versioned, but global flags, error codes and descriptor fields may change with the version rules in [API stability](API_STABILITY.md). An extension capability declaration is not permission to bypass core validation.
- Fuzzing and stress runs find reachable faults; they do not prove their absence. Regression seeds and bounded stress tests are part of ordinary verification.

## Upgrade behavior

Earlier immutable tags remain available as rollback targets. Upgrades must follow [upgrade and migration notes](MIGRATION.md), read `CHANGELOG.md`, and verify release checksums described in [release engineering](RELEASE_ENGINEERING.md).

## Off-heap / mapped storage (T15, parsial)

- Mmap read-only (`storage.MmapReadOnly`/`MmapReadOnlyRegion`) tersedia sebagai jalur opsional Windows/Linux dengan fallback `OpenFileReadOnly`/`BoundedReaderAt`.
- Byte ter-map tidak dihitung sebagai resident RAM; `storage.Stats()` melaporkan mapped virtual bytes/open mappings/outstanding handles. `ResidentBytes()` best-effort (Linux `/proc/self/statm`; Windows/other dapat `ErrUnsupportedBackend`).
- Materialisasi lazy per-parameter tersedia untuk load GGUF (lazy storage dimaterialisasi tepat pada akses kernel pertama; jalur cache tetap dipakai untuk target float64 dan mode eager mematerialisasi saat bind). Jalur packed-quantized tersedia di level kernel (`compute.PackedDot`/`PackedMatVec`, `nn.PackedLinear`) dan pembacaan source mapped, tetapi wiring ke konstruksi transformer masih tertunda.
- Eviction cache materialisasi sadar sesi+budget (entry aktif tidak pernah di-evict; retensi idle dibatasi reservoir budget) sudah terpasang di loader GGUF; pemicu eviction langsung dari lifecycle KV-cache generation belum ter-wire.
- Anggaran aktivasi bersifat opt-in: tensor hasil operasi `nn` (forward dan backward lewat `nn.Context` berbudget, termasuk snapshot tape dan output attention) serta pertumbuhan KV cache lewat `CachePolicy.Budget` dicadangkan dari `memory.Budget` (kategori `activations`/`kv_cache`); salinan temporer internal aritmetika tensor autograd primitif dan salinan akumulasi gradien di dalam backward masih heap dan tidak terbudget.
- Test mapped paths terverifikasi native di Windows AMD64 dan Linux AMD64 (guest WSL2), dan pada Linux ARM64 oleh job CI `test (ubuntu-24.04-arm, arm64)` yang sukses untuk suite penuh (run 48221952966 pada commit basis `2c6d159`); emulasi qemu-aarch64 sebelumnya bukan bukti native dan tidak lagi menjadi satu-satunya bukti ARM64.
