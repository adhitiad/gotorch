# GoTorch Competitive Targets — Candle, Burn, PyTorch, TensorFlow

> **Purpose:** define what “compete with four frameworks” means in measurable engineering terms.
> **Date reviewed:** 2026-12-10
> **Project direction:** Go-native AI & Deep Learning Framework
> **Status:** strategic comparison baseline; not a claim of parity.

## 1. Decision

The four frameworks are explicit targets, but they occupy different product positions. GoTorch must not collapse them into one score or attempt complete feature parity in one release.

The first competitive wedge is a **Go-native, CPU-first end-to-end workflow**: model artifact loading, exact tokenization, decoder inference, small-model training, LoRA, checkpointing and deployment from Go without Python in the mandatory core runtime. The longer path adds compiler coverage, production distributed execution, and physical accelerators.

## 2. What the four frameworks actually compete on

| Framework | Current product strength to measure | Official reference |
|---|---|---|
| **Candle (Rust)** | Minimalist Rust ML framework with performance-focused CPU support, optional MKL/Accelerate, CUDA and multi-GPU NCCL, WASM, model examples/model zoo, and SafeTensors loading. Strong comparator for lightweight native inference/runtime and model deployment. | https://github.com/huggingface/candle |
| **Burn (Rust)** | General Rust deep-learning framework covering tensors, autodiff, neural modules, optimizers, data/training and model storage; modular CPU, CUDA, ROCm, Metal, Vulkan, WebGPU and WASM paths; quantization on declared backends. Strong comparator for a Rust-native full framework and backend architecture. | https://burn.dev/docs/burn/ |
| **PyTorch (Python/C++)** | Broad general-purpose tensor/autograd/NN ecosystem. torch.compile supports training through AOTAutograd and integrates with DDP; its scope is much broader than one LLM runtime. Strong comparator for operator/model/training/compiler maturity and ecosystem. | https://docs.pytorch.org/docs/stable/ |
| **TensorFlow (Python/C++)** | Keras training APIs, graph execution through tf.function, and tf.distribute.Strategy for multiple GPUs, machines and TPUs. Strong comparator for production training workflow, graph execution, and distributed hardware scale. | https://www.tensorflow.org/guide/distributed_training |

These profiles are evidence-based summaries of each project's official documentation as reviewed on the date above. They are not a claim that every feature is available in every build, hardware configuration, or version.

## 3. GoTorch baseline and honest gaps

| Dimension | GoTorch baseline observed | Competitive gap |
|---|---|---|
| Language/runtime | Go-native source tree; mandatory Pure Go reference path; optional SIMD/BLAS paths | Must prove practical performance and deployment quality against Rust/native implementations. |
| Tensor/autograd/NN | Existing tensor, autograd and NN code with numerical conformance workstreams | Broader operator coverage, model-level gradients and mature developer ergonomics remain to be demonstrated against all four. |
| CPU compute | Pure Go, experimental SIMD and optional OpenBLAS | Needs common-op and end-to-end model benchmarks on identical machines and thread budgets. |
| Model interoperability | Bounded ONNX/GGUF; experimental HF Llama/Mistral/Qwen2 metadata mappings; HF SafeTensors builder has synthetic test coverage | No pinned real Hugging Face SafeTensors model has passed the GoTorch end-to-end loader and exact tokenizer parity yet. |
| LLM inference | Real Qwen2.5-0.5B Q4_0 GGUF qualification and incremental KV-state path in TASK_30 | Current performance, model families, quantization formats, batching and output parity are still narrow. |
| Training / PEFT | Training, SFT, DPO, optimizers and src/peft foundations exist; CLI samples are not model-backed LLM fine-tuning qualification | Need a real pretrained decoder SFT + LoRA train/save/load/inference workflow with gradient and checkpoint-resume evidence. |
| Compiler | Existing graph compiler and a bounded selected EncoderBlock lowering path | Decoder-only model lowering and compiled training/backward are not established. |
| Physical accelerators | GPU/TPU/NPU contracts/reference paths exist | No physical GPU/TPU/NPU kernel execution is claimed. |
| Distributed | Local/process/loopback foundations exist | Separate physical host and production fleet qualification remain open under TASK_31. |
| Ecosystem | Go API, docs and CLI foundations | Adoption, external contributions, examples, model zoo, plug-in/backend maturity and support breadth remain far behind mature ecosystems. |

## 4. Competitive workstreams

### Lane A — Native CPU inference and deployment

Compare identical supported model weights, tokenizer, prompt tokens, context, dtype/quantization, thread count and hardware. Measure model loading, warm-up, prefill, time-to-first-token, decode tokens/second, inter-token latency, peak RSS, allocations and output correctness.

Primary comparisons: Candle, PyTorch and Burn. TensorFlow remains in the target matrix; include it when exact model semantics and artifact pathway can be reproduced. Any conversion step is reported separately and also included in an end-to-end user-cost result.

### Lane B — Tensor, NN and training correctness/performance

Start with common tensor operations and a small MLP/conv workload. Compare forward, backward, optimizer updates, gradient norms, convergence, step time, allocations and memory. Use identical shapes, dtype, seeds, data ordering, batch size, optimizer and thread budget.

Then compare a decoder training workload only after the exact same architecture, weights, dataset, objective, tokens seen, optimizer and precision can be run. SFT/LoRA comparisons must not be replaced by an unrelated CNN or MLP and presented as LLM fine-tuning parity.

### Lane C — Compiler and runtime

Measure eager versus compiled outputs/gradients where supported, compilation/setup time separately from steady-state execution, graph specialization/shape constraints, fusion, memory reuse and failure/fallback behavior. PyTorch torch.compile, Burn backend/fusion paths and TensorFlow graph execution have different capture and execution models; document those differences rather than pretending the APIs are identical.

### Lane D — Scaling and hardware

Treat physical GPU acceleration and multi-host distributed execution as independent qualification gates. A host-memory reference adapter, cross-build, WSL2, multiple local processes, or loopback test is not evidence of physical accelerator execution or multi-host production support.

## 5. Fair comparison protocol

Every benchmark record must include exact source commit and framework version; operating system, CPU model, core topology, RAM, power policy and toolchain/compiler versions; backend, build flags, SIMD/BLAS options, thread counts and affinity where controlled; model repository, immutable revision, file checksums, tokenizer revision and prompt/data fixture hashes; dtype, quantization format, batch size, context/input/output tokens and sequence lengths; cold and warm runs, repetitions, median and dispersion, plus raw machine-readable results; and correctness criteria.

Use separate result tables for kernel microbenchmarks, tensor/autograd/NN operation suites, complete model load and inference, end-to-end training/fine-tuning, memory/resource measurements, and scaling/hardware acceleration.

Mark each framework/workload as **comparable**, **partially comparable**, **unsupported**, or **not run**, with a reason. Never change model, tokenizer, precision or workload silently to fill a table. Avoid one composite leaderboard until a meaningful weighted methodology is justified and disclosed.

## 6. Roadmap priorities

1. Close the real Hugging Face/SafeTensors + tokenizer vertical slice in TASK_32.
2. Use the same model family to extend decoder compiler coverage (TASK_33) and model-backed SFT (TASK_34).
3. Add model-backed LoRA and artifact lifecycle (TASK_35).
4. Expand only justified quantized formats (TASK_36), keeping the existing packed formats intact.
5. Produce comparable CPU and training benchmark evidence (TASK_37) using TASK_12 infrastructure.
6. Only then expand claims about physical accelerators and production multi-host execution through separately verified workstreams.

## 7. Non-goals

- Clone all PyTorch/TensorFlow APIs or claim drop-in compatibility.
- Win every accelerator/backend dimension before GoTorch proves a stable CPU reference implementation.
- Rank frameworks from different models, hardware, tokenizers, precision, datasets or objectives.
- Treat downloads, GitHub stars, model count or source-file count as technical parity evidence.