# Core Contracts

These contracts define subsystem boundaries before implementation expands. Their initial Go APIs live in the packages listed below; they do not imply that the corresponding execution engines already exist.

## Dtype and shape

- `dtype.DType` is an explicit, validated element-type identifier with a defined byte width.
- `shape.Shape` is immutable through its public API. Dimensions are non-negative; rank zero is a scalar with one element; any zero-sized dimension produces zero elements.
- Element-count and byte-span arithmetic must detect signed integer overflow before allocation or slicing.

## Tensor metadata

A tensor descriptor defines dtype, shape, element strides, layout, storage, ownership, mutability, and placement. The `tensor.Metadata` value covers dtype, shape, strides, and derived contiguous/strided layout only. It owns no storage; the owning `tensor.Tensor` lifecycle adds storage ownership described below.

Strides are measured in elements. Negative strides are not accepted by the initial contract. A view must keep its backing storage alive for its entire lifetime; aliasing and overlapping-write rules must be made explicit before mutable views are exposed.

### Owning Tensor and storage

- `tensor.Tensor` owns exactly one `storage.Storage` handle. Do not copy a Tensor after first use; use `Retain` to obtain a separate handle with an independent `Close` lifecycle.
- `Close` is idempotent. The zero value owns no resources; its methods other than `Close` return `errs.ErrInvalidState`. Closing the zero value is safe.
- Constructors allocate contiguous storage. Rank zero has one element; any zero dimension has zero elements and owns a valid zero-byte storage handle.
- The Pure Go `storage.HeapAllocator` returns zero-initialized storage. Every retained storage handle is released independently; the allocation is reclaimed after its final handle is released.
- Typed construction and access encode/decode fixed-width values in little-endian form. `From` and `Write` copy input values; `Read` returns a new packed row-major copy. No typed slice aliases internal storage.
- `Metadata.ElementOffset` calculates a checked physical element offset from strides; `LinearIndex` calculates the row-major logical index. `At` and `Set` address one logical element with dtype and bounds validation.
- Tensor views (`Slice`, `Narrow`, `Select`, `Reshape`, `Transpose`, `BroadcastTo`) retain an independent storage handle. View handles have independent `Close` lifetimes but share mutations with the same allocation.
- Slices use positive steps and end-exclusive bounds. Negative strides are not supported. Reshape is a metadata-only view and therefore requires contiguous input.
- Broadcast expansion uses zero strides. Reads are supported; bulk `Write` rejects layouts whose uniqueness cannot be proven with `errs.ErrOverlappingWrite`. A single indexed `Set` is deterministic and visible through aliases.
- `Copy` and `Contiguous` always return independent row-major allocations, even when the source is already contiguous.
- `MarshalBinary` emits a versioned, little-endian logical snapshot. `UnmarshalBinary` validates magic, format version, dtype, dimensions, payload length and canonical Bool bytes before installing a new allocation; it requires a zero or closed receiver.
- No raw backing slice or mutable storage handle is exposed by Tensor.

## Broadcasting rules

Broadcasting memungkinkan tensor dengan bentuk yang berbeda dioperasikan bersama tanpa menyalin data secara eksplisit. Aturan berikut digunakan untuk semua operasi bawaan GoTorch:

- **Kompatibilitas shape:** Dua shape kompatibel jika, untuk setiap dimensi dari kanan ke kiri, ukuran masing-masing sama atau salah satunya bernilai 1. Dimensi yang hilang di sisi kiri diperlakukan sebagai 1.
- **Hasil shape:** Dimensi output adalah maksimum dari ukuran masing-masing input pada setiap dimensi.
- **Stride broadcast:** Dimensi dengan ukuran 1 pada input menerima stride 0, sehingga elemen yang sama dibaca berulang tanpa penyalinan data.
- **Rank berbeda:** Tensor dengan rank lebih sedikit diperlakukan sebagai memiliki dimensi 1 di depan (kiri) hingga rank sama dengan input lain.
- **Skalar:** Skalar (rank 0) dapat dibroadcast dengan tensor apapun; hasilnya memiliki shape tensor lainnya.
- **Singleton dimension:** Dimensi dengan ukuran 1 dapat diperluas ke ukuran apa pun melalui stride 0.
- **Backward broadcast (unbroadcast):** Saat backward melalui operasi yang mebroadcast, gradient dikurangi (sum) ke shape input asal. Dimensi yang di-broadcast di input (ukuran 1 yang diperluas) akan di-sum pada dimensi tersebut sehingga gradient cocok dengan shape input asli.
- **Error broadcasting:** Shape yang tidak kompatibel menghasilkan `errs.ErrInvalidShape` tanpa alokasi output.

## Automatic differentiation

- Each autograd.Tape owns an append-only graph, private snapshots of node values, and committed gradient buffers. Variables are immutable handles identified by Tape and node ID.
- NewVariable and Apply deep-copy their input/output Tensor values. Public Value/Grad accessors return independent copies. The graph remains valid until Tape.Close; Close releases every graph value and gradient.
- Graph parents must exist before a node is appended and must belong to the same Tape. This preserves topological order and prevents cycles through the public API.
- Differentiable dtypes are float32 and float64 only. Integer, Bool, Float16/BFloat16 bit payloads and complex tensors are not differentiable.
- Reverse mode applies one vector-Jacobian product per operation in reverse topological order. Each rule returns one shape/dtype-compatible gradient per input; the engine validates and owns these returned tensors.
- Gradients accumulate across repeated Backward calls. ZeroGrad clears all or selected Variables. A Backward failure or cancellation must not partially replace previously committed gradients.
- JVP rules are optional per operation. A node reached by a tangent without a forward rule must fail explicitly rather than silently return zero.
- Built-in Add/Mul/Sum are equal-shape, float32/float64 correctness primitives. Broadcasting, matrix operations, general CPU kernels and parallel backward scheduling remain outside this API.
- A Tape serializes graph mutation, Backward, JVP, ZeroGrad and Close. Callbacks receive independent snapshots, must honor context cancellation, and must not retain or close borrowed snapshots.

See [Autograd API](../api/AUTOGRAD_API.md) for usage, ownership, callback contracts and numerical limits.

## Storage ownership

`storage.Storage` is an independently releasable handle to a shared allocation:

- `Retain` returns a distinct handle that must be released independently.
- `Release` relinquishes only the calling handle. Repeated release returns `errs.ErrStorageReleased`.
- Reads and writes after release fail. Implementations follow `io.ReaderAt`/`io.WriterAt` range semantics.
- Asynchronous work and views retain storage until their final use is complete.
- Allocation size, offsets, and lengths are validated before use; range checks must not overflow.

The storage contract defines the interface and range validator; the implementation provides a concrete Pure Go heap allocator.

## Kernel and backend

A kernel declares its operation and primary compute dtype/layout. A backend's support decision may inspect the full invocation because some operations have different input and output signatures. Every invocation argument binds validated tensor metadata to a storage handle and base offset.

The reference implementation will define correctness. SIMD and BLAS/LAPACK implementations are optional optimized paths and must be differentially tested against the reference implementation. A backend may not retain invocation slices or borrowed storage handles after its execution call returns.

### Optional BLAS backend

- The optional OpenBLAS adapter is available only with the `gotorch_blas` build tag on Linux/Windows and an explicit `GOTORCH_OPENBLAS_LIBRARY` path.
- The initial native operation is contiguous rank-2 float32/float64 `matmul` through CBLAS SGEMM/DGEMM. No LAPACK routine is claimed until a matching GoTorch kernel contract exists.
- Native execution stages storage into Go-owned typed slices, checks cancellation before/after the non-interruptible vendor call, and validates dimensions against the CBLAS integer ABI.
- OpenBLAS thread count is process-global. The adapter serializes thread-count save/set/call/restore and computes a per-call ceiling from `ExecutionPolicy{GoWorkers, BLASThreads}`; it never mutates `GOMAXPROCS`.
- Callers must stop starting new work before closing the registry. `compute.Registry.Close` prevents new registration and dispatch, closes registered closable backends in reverse registration order, waits for each backend's own `Close` synchronization to drain in-flight work, releases the registry's backend references, and aggregates the resulting errors. The scalar reference backend remains mandatory and is always registered last.

## Execution and lifecycle

Long-running operations accept `context.Context`, use bounded resources, and honor cancellation at safe boundaries. Runtime components start in dependency order and stop in reverse order. A component whose `Start` fails is responsible for cleaning up its own partial startup; the manager rolls back components that had already started. Shutdown is best-effort across all components and reports joined errors.

### Bagian operasi yang tidak dapat dibatalkan

Beberapa panggilan native atau internal tidak dapat diinterupsi setelah dimulai. Bagian berikut tidak dapat dibatalkan dan harus diketahui oleh pemanggil:

- Panggilan vendor BLAS/LAPACK (misalnya OpenBLAS SGEMM/DGEMM) yang berjalan tanpa interupsi saat vendor call aktif. Cancellation hanya diperiksa sebelum dan setelah panggilan vendor, tidak di tengah.
- Pemetaan memori (mmap) dan operasi I/O sinkron yang sudah melangkah ke kernel OS.
- Alokasi besar yang masih berlangsung dalam satu alokasi kontigu; cancellation hanya diperiksa sebelum alokasi dimulai.

Jika operasi mencakup bagian non-cancellable, API harus mencatatnya secara eksplisit dan mengembalikan error (bukan panic) saat context sudah dibatalkan sebelum bagian tersebut dimulai. Output yang tertulis sebagian pada saat gagal harus dibuang atau ditimpa oleh pemanggil.

### Scheduler

- `scheduler.Scheduler` owns a fixed number of workers and a bounded queue. `Config.Validate` rejects zero workers and queue or chunk sizes above the published limits; construction never creates unbounded goroutines or buffers.
- `Submit` waits for queue space while honoring the caller's context; `TrySubmit` never waits and returns `ErrQueueFull` when the queue is full. `Future.Wait` returns the task result or the caller's cancellation error.
- Every task receives a context derived from both its caller and the scheduler. Cancellation of either propagates to the task at safe boundaries; tasks must honor that context.
- A panicking task is contained as `*PanicError` with the panic value and stack, counted as a failure, and cannot terminate a worker. `OnError`, when configured, observes task errors and is itself protected against panics.
- `ParallelFor` splits work into bounded chunks and joins chunk errors. A call made with a worker context runs chunks inline so nested parallelism cannot consume the pool or deadlock on a full queue.
- `Close` stops admission, cancels in-flight work, waits for submissions and workers to drain, and is idempotent. A bounded `Close` context can time out while a non-cooperative task is still running; the shutdown continues in the background.
- `scheduler.Policy` mirrors `compute.ExecutionPolicy`, so the worker pool and optional BLAS adapter derive their CPU budget from the same formula and never modify `GOMAXPROCS`.

## Memory

- Parameter storage, caller-owned inputs/outputs, temporary activations, workspace, and distributed staging have distinct lifetimes.
- Views retain backing storage.
- A buffer cannot be reused while any view or asynchronous operation references it.
- Pooling is an optimization, not an ownership model.
- `sync.Pool` is opportunistic and must not be used for deterministic resource accounting.
- Arena reset is legal only after all allocations from the arena are dead.
- `memory.Pool` is a deterministic `storage.Allocator`: cached buffers are keyed by exact size, zeroed before reuse, and returned only after the final retained handle is released.
- `memory.Arena` is a fixed-capacity, 8-byte-aligned bump allocator; `memory.Workspace` validates all arenas before reset and closes them in reverse registration order.
- Pool, arena and workspace statistics expose active, allocated, cached and peak bytes plus reuse and rejection counters; limits fail with explicit errors instead of silent growth.

## Distributed identity

A distributed identity includes run ID, worker ID, rank, world size, and membership epoch. A membership snapshot must use one run/epoch/world-size tuple, have unique worker IDs, and contain every rank exactly once. IDs are opaque values supplied by the coordinator.

Collectives must define rank membership, ordering, shape compatibility, timeout, cancellation, bounded payloads, retries/idempotency, and failure behavior. Distributed transport must not leak into ordinary local tensor operations.

## Public API

Public APIs document error behavior, concurrency safety, mutation, ownership, dtype conversion, and compatibility guarantees. Errors preserve context and support `errors.Is`/`errors.As`; ordinary invalid input must not panic.

## Implementation map

- `errs`: stable sentinel errors.
- `dtype`, `shape`, `tensor`: metadata and checked arithmetic, plus the owning Tensor API.
- `storage`: ownership-aware storage interface and Pure Go heap allocator.
- `compute`: kernel specification, invocation, backend interface, and pre-dispatch validation.
- `runtime`: component lifecycle manager.
- `distributed`: identity and membership validation.
- `platform`: primary and compatibility target classification.

See [`implementation notes`](ARCHITECTURE.md) for the foundation limits and exit gates, and [the project checklist](../README.md) for task status.

## CPU compute

- `compute.Registry` dispatches to the first registered backend that supports the operation signature. Registration order is stable and is the precedence rule.
- `compute.ReferenceCPUBackend` is the mandatory Pure Go scalar baseline for float32/float64 elementwise arithmetic, unary math, full sum/mean reductions and rank-2 matrix multiplication.
- Reference kernels accept strided input metadata and require contiguous caller-owned outputs. They do not broadcast shapes or allocate storage.
- Reductions and matrix products accumulate in float64 and cast once to the output dtype; traversal order is logical row-major and deterministic.
- IEEE-754 division/log behavior is retained; ReLU propagates NaN. Cancellation may leave a caller-provided output partially written, so failed outputs must be discarded or overwritten.
- SIMD and BLAS backends are optional and must be registered ahead of the scalar backend only after capability checks, numerical differential tests and reproducible benchmarks.

## Neural networks, transformers and PEFT

- `nn.Context` binds one `autograd.Tape` to cached parameter leaves for a single training step. Layer forwards obtain parameters through `Context.Variable` so a parameter is not duplicated as a second leaf.
- `nn.Module` owns parameters and persistent buffers, propagates train/eval mode through its children, and reports fully qualified, lexicographically sorted names. `nn.StateDict` stores copies in a versioned binary format with sorted names; loading matches by exact name.
- Neural-network differential operations are registered on a tape through `nn.NewTape` or the idempotent `nn.RegisterOperations`. Backward hooks return gradients in input order; non-differentiable int64 control inputs return empty gradients.
- `Linear` uses weight `[out, in]` and computes `input @ weightᵀ` for `[batch, in]` input. Conv2D and pooling support NCHW layout only. Attention uses `[batch, heads, time, dim]` layouts, an additive mask, and max-subtracted softmax; key/value heads may be grouped for GQA/MQA.
- Optimizer state is keyed by full parameter name and serialized in sorted order. `SGD` uses coupled L2 decay; Adam and AdamW differ by coupled pre-gradient decay versus decoupled post-correction decay. Schedulers mutate the optimizer learning rate explicitly and never mutate process-wide runtime settings.
- PEFT targeting matches glob patterns on full parameter names. LoRA wraps a `Projector`, keeps the base frozen by default, and merge/unmerge operates through `LinearLike` base weights with rollback. IA3, prompt tuning and prefix tuning are prototypes with explicit contract limits; prefix tuning does not own masks or multi-layer state.
- See [`neural networks`](../api/NEURAL_NETWORKS.md) for layer, loss, optimizer, transformer and adapter semantics, and [the project checklist](../README.md) for status.

## Data engine contracts

- `data.Sample` owns a copied field map but borrows field values. Empty names and nil values are rejected; names are reported in sorted order.
- `data.Dataset` is finite and random-access: `Len` is stable, `At` validates context and index, returns an independent field map, and supports bounded concurrent readers. `Close` is idempotent and `At` after close fails with `errs.ErrInvalidState`.
- `data.Sampler` has no hidden cursor. It maps an epoch position to a dataset index deterministically, supports concurrent calls, and may emit a different number of positions than the dataset length. Sequential sampling is the identity map; random sampling uses a seeded local RNG to build one immutable permutation, never the global RNG.
- `data.Batch` pairs each sample with its source dataset index. Both slices are copied at construction, must be non-empty and equal in length, and are immutable through the public API.
- `data.Batcher` resolves sampler positions into batches with an explicit `KeepLast` or `DropLast` policy, a caller-supplied `CollateFunc`, and context checks before each read. It holds no cursor. If cancellation occurs mid-read, `ctx.Err` wins over the step error.
- `data.Transform` maps a sample without mutation. `TransformChain` composes transforms in order with context checks and defensive clones; `RequireFields` validates required names; `CollateWithTransform` applies a chain per sample before collation. Transforms themselves own no workers or queues.
- `data.DataLoader` adds bounded prefetch: a fixed worker count and prefetch depth, one dispatcher that preserves batch-index order, and `Close` that cancels and joins every goroutine. `Next` returns `io.EOF` at the end, `ctx.Err` on cancellation, or the first worker error.
- `data.Cache[V]` is an optional context-aware key/value contract; `MemoryCache[V]` is a bounded concurrent LRU. `data.Source` is a sequential reader and `NewSourceDataset` materializes at most a caller-specified number of samples into a bounded `Dataset`. `data.JSONLSource` and `data.CSVSource` implement streaming JSONL/NDJSON and CSV adapters directly in Go using the standard library; they produce `Sample` values from newline-delimited JSON objects and CSV rows (first row = header), respectively.
- `data.Tokenizer` maps text to token IDs and back deterministically. `Encode`/`Decode` take `context.Context`, support cancellation, and are safe for concurrent calls. `Encoding` holds IDs, tokens, character offsets, and a special-token mask, all defensively copied. `ByteTokenizer` is a deterministic reference implementation (one ID per byte; BOS/EOS wrapped). `NewCharLevelBPETokenizer` and `NewByteLevelBPETokenizer` implement BPE with merge-rank training; `Train` builds vocabulary and merge rules deterministically, and `Encode` applies merges in rank order. `NewWordPieceTokenizer` implements WordPiece with longest-match-first segmentation and `##` continuation prefix. `NewUnigramTokenizer` implements SentencePiece/Unigram with unigram language model probabilities and dynamic-programming segmentation. `data.TokenizerConfig` loads tokenizer assets directly from files: `vocab.json`/`vocab.txt`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`, and `tokenizer_config.json`; `FromDirectory` and `FromFiles` build configs, `Validate` checks consistency, and lookups (`SpecialTokenID`, `TokenForID`, `IDForToken`, `SortedVocab`) provide bidirectional access. Special token names are constants; `DefaultSpecialIDs` reserves IDs 0..6. Invalid input wraps `errs` sentinels and cancellation is returned as `ctx.Err`.
- `data.InstructionSample` and `data.PreferenceSample` define SFT and DPO dataset schemas with field validation. `data.DatasetSchema` distinguishes instruction vs preference. `data.TruncationPolicy` (`TruncateEnd`/`TruncateStart`/`TruncateNone`) and `data.Truncate` bound sequence lengths. `data.CausalMask`, `data.BidirectionalMask`, and `data.LossMask` generate attention/loss masks. `data.InstructionCollate` and `data.DPOCollate` implement SFT/DPO collation with truncation, padding, and per-sample loss masks. `data.ValidateSchema` checks required fields per schema.
- `data.DatasetFormatter` transforms samples into a fixed field order with required-field validation. `data.FormatDataset` applies a formatter to every sample in a dataset. `data.DatasetNormalizer` computes per-column statistics and normalizes numeric columns using min-max/z-score/none and text columns using lowercase/trim/collapse-whitespace. All slices are defensively copied; context cancellation is honored.
- Errors wrap `errs` sentinels and support `errors.Is`; cancellation is returned as `ctx.Err`. Dataset files and remote records remain untrusted input for later adapters.
- See [`the data engine`](../api/DATA_ENGINE.md) for the implemented contract slice and [the project checklist](../README.md) for status.

## Compiler contracts

- `data.Compiler` Graph: `Data` holds `ID`, `DType`, `Shape`, and `From` fields. `Sampler` has no hidden cursor. It maps an epoch position to a dataset index deterministically, supports concurrent calls, and may emit a different number of positions than the dataset length. Sequential sampling is the identity map; random sampling uses a seeded local RNG to build one immutable permutation, never the global RNG.
- `data.Batch` pairs each sample with its source dataset index. Both slices are copied at construction, must be non-empty and equal in length, and are immutable through the public API.
- `data.Batcher` resolves sampler positions into batches with an explicit `KeepLast` or `DropLast` policy, a caller-supplied `CollateFunc`, and context checks before each read. It holds no cursor. If cancellation occurs mid-read, `ctx.Err` wins over the step error.
- `data.Transform` maps a sample without mutation. `TransformChain` composes transforms in order with context checks and defensive clones; `RequireFields` validates required names; `CollateWithTransform` applies a chain per sample before collation. Transforms themselves own no workers or queues.
- `data.DataLoader` adds bounded prefetch: a fixed worker count and prefetch depth, one dispatcher that preserves batch-index order, and `Close` that cancels and joins every goroutine. `Next` returns `io.EOF` at the end, `ctx.Err` on cancellation, or the first worker error.
- `data.Cache[V]` is an optional context-aware key/value contract; `MemoryCache[V]` is a bounded concurrent LRU. `data.Source` is a sequential reader and `NewSourceDataset` materializes at most a caller-specified number of samples into a bounded `Dataset`. `data.JSONLSource` and `data.CSVSource` implement streaming JSONL/NDJSON and CSV adapters directly in Go using the standard library; they produce `Sample` values from newline-delimited JSON objects and CSV rows (first row = header), respectively.
- `data.Tokenizer` maps text to token IDs and back deterministically. `Encode`/`Decode` take `context.Context`, support cancellation, and are safe for concurrent calls. `Encoding` holds IDs, tokens, character offsets, and a special-token mask, all defensively copied. `ByteTokenizer` is a deterministic reference implementation (one ID per byte; BOS/EOS wrapped). `NewCharLevelBPETokenizer` and `NewByteLevelBPETokenizer` implement BPE with merge-rank training; `Train` builds vocabulary and merge rules deterministically, and `Encode` applies merges in rank order. `NewWordPieceTokenizer` implements WordPiece with longest-match-first segmentation and `##` continuation prefix. `NewUnigramTokenizer` implements SentencePiece/Unigram with unigram language model probabilities and dynamic-programming segmentation. `data.TokenizerConfig` loads tokenizer assets directly from files: `vocab.json`/`vocab.txt`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`, and `tokenizer_config.json`; `FromDirectory` and `FromFiles` build configs, `Validate` checks consistency, and lookups (`SpecialTokenID`, `TokenForID`, `IDForToken`, `SortedVocab`) provide bidirectional access. Special token names are constants; `DefaultSpecialIDs` reserves IDs 0..6. Invalid input wraps `errs` sentinels and cancellation is returned as `ctx.Err`.
- `data.InstructionSample` and `data.PreferenceSample` define SFT and DPO dataset schemas with field validation. `data.DatasetSchema` distinguishes instruction vs preference. `data.TruncationPolicy` (`TruncateEnd`/`TruncateStart`/`TruncateNone`) and `data.Truncate` bound sequence lengths. `data.CausalMask`, `data.BidirectionalMask`, and `data.LossMask` generate attention/loss masks. `data.InstructionCollate` and `data.DPOCollate` implement SFT/DPO collation with truncation, padding, and per-sample loss masks. `data.ValidateSchema` checks required fields per schema.
- `data.DatasetFormatter` transforms samples into a fixed field order with required-field validation. `data.FormatDataset` applies a formatter to every sample in a dataset. `data.DatasetNormalizer` computes per-column statistics and normalizes numeric columns using min-max/z-score/none and text columns using lowercase/trim/collapse-whitespace. All slices are defensively copied; context cancellation is honored.
- Errors wrap `errs` sentinels and support `errors.Is`; cancellation is returned as `ctx.Err`. Dataset files and remote records remain untrusted input for later adapters.
- See [`the data engine`](../api/DATA_ENGINE.md) for the implemented contract slice and [the project checklist](../README.md) for status.

## Compiler contracts

- `data.compiler.Graph` is a directed acyclic graph of `Node` and `Value` nodes. Every node and value has a stable, immutable ID (`NodeID`/`ValueID`) assigned at creation and never reused. `Dataset` provides random access to a finite, ordered collection of samples.
- `Graph.AddValue(ctx, dtype, shape)` creates a typed value. `Graph.AddNode(op, inputs...)` creates a node and automatically creates an output value. `Graph.At(index)` and `Graph.Value(id)` provide lookups.
- `Graph.Validate` checks: all node inputs reference existing values, all values are produced by at most one node, and the graph is a DAG (no cycles). `Graph.ValidateWithArity` additionally checks that every node respects the expected input arity for its op type.
- `Compiler.InferNodeOutput(n)` infers the output dtype/shape for a node based on its op type and input values. `Compiler.InferGraph(g)` walks the graph in topological order and infers the dtype/shape of every node output, returning a map from `ValueID` to `InferenceResult`. `Compiler.AssignInferredOutputs(g)` runs `InferGraph` and writes the inferred dtype/shape back onto each node's output values.
- `Compiler.ConstantFold(g)` folds constant operations: if all inputs to a node are constant values, the node is replaced with a constant node containing the computed result. The fold is repeated until no further changes occur, enabling chained folding.
- `Compiler.EliminateDeadCode(g)` removes nodes that do not contribute to any output node. A node is live if it is an `Output` node or if its output is an input to a live node. All other nodes and their outputs are removed from the graph.
- `Compiler.FuseGraph(g)` applies fusion repeatedly until no more fusions are possible. Fusion rules: `Add + Relu -> FusedAddRelu`, `Mul + Add -> FusedMulAdd`, `Add + Add -> FusedAddAdd`, `Mul + Mul -> FusedMulMul`. Operand-fanout validation rejects fusion when an intermediate result has multiple consumers. Fused graph passes validation (valid types/shapes, acyclic). Fusion preserves topological execution order: the fused node is inserted at the original producer's position so consumers (e.g. `OpOutput`) execute after it.
- Differential testing (differential testing): compiled graph execution through `ExecutionEngine` must produce numerically equivalent results to an eager Pure Go reference for element-wise (add, mul, relu), matmul, chained, constant-valued, and fused-graph computations. Tolerances: absolute 1e-5, relative 1e-4 for float32.
- Benchmarks (benchmarks): compile cost (NewExecutionPlan, InferGraph, AssignInferredOutputs, ConstantFold, EliminateDeadCode, FuseGraph, full pipeline) and execution cost (ExecutionEngine.Run) are benchmarked separately so compile overhead can be measured independently from execution overhead.
- `Compiler.DataLoader` adds bounded prefetch execution: `DataLoader` wraps `Batcher`/`Dataset`/`Sampler` into a bounded-prefetch pipeline with fixed worker count and reordering dispatcher; `BatchIterator` preserves batch-index order; `Close` cancels and joins all goroutines; `Next` returns `io.EOF` at epoch end, `ctx.Err` on cancellation, or first worker error. `Cache[V]` provides bounded concurrent LRU with `Get`/`Put`/`Delete`/`Len`/`Close`. `Source`/`SliceSource` provide sequential reading; `NewSourceDataset` materializes up to `maxSamples` into a bounded `Dataset`. `Transform` maps samples without mutation; `TransformChain` composes transforms; `CollateWithTransform` applies transforms before collation. The Windows host has no C compiler, so `go test -race` could not run locally; Linux native CI remains the race source of truth.
- `data.MemoryPlan` allocates each value to a bounded channel or ordered channel. `MemoryPlan` maps each value to an allocator slot; values whose live ranges do not overlap may share the same allocator slot. `MemoryPlan.Validate` checks that no two simultaneously live values share an allocator slot; `MemoryPlan.MaxAllocators` returns the maximum number of simultaneously live allocators; `MemoryPlan.TotalBytes` returns the sum of all value sizes; `MemoryPlan.PeakBytes` returns an upper bound on concurrent memory usage.

## Training and inference runtime

- `training.Config` defines training parameters: epochs (positive), learning rate (positive), gradient clip norm (zero or negative = disabled), seed, and optional epoch timeout. `NewConfig` validates and applies defaults (seed = 42).
- `training.Trainer` runs the training loop: for each epoch, iterates batches via `TrainStep`, calls callbacks at train/epoch/batch boundaries, honors context cancellation, and returns `TrainResult` with epochs completed, final loss, per-epoch results, and total duration. A failed batch or epoch stops training and propagates the error.
- `training.Callback` defines lifecycle hooks: `OnTrainStart`, `OnTrainEnd`, `OnEpochStart`, `OnEpochEnd`, `OnBatchStart`, `OnBatchEnd`. `CallbackFunc` adapts a single function; `MultiCallback` combines multiple callbacks.
- `training.TrainStep` processes one batch: forward, compute loss, backward, return loss. Gradient zeroing before backward is the step implementation's responsibility.
- All training errors wrap `errs` sentinels and support `errors.Is`; nil receivers and nil context are rejected with `errs.ErrInvalidState` / `context.Canceled`.
- `training.Checkpoint` defines a stable checkpoint schema with magic `GOTCKPT0`, versioned format (current version 2), and atomic file save/load. A checkpoint stores: model state (`nn.StateDict`), optimizer state (encoded bytes), scheduler state (step + learning rate), epoch, step, learning rate, RNG seed, RNG draw count, and optional metadata. `MarshalBinary`/`UnmarshalBinary` encode/decode the binary format; `Save` writes atomically via temp file + rename; `Load` reads and validates. Backward compatible with version 1 checkpoints. Unsupported versions are rejected with `errs.ErrUnsupportedSerializationVersion`.
- `training.ResumeManager` manages resume from checkpoint: `CheckpointExists` checks file presence, `Resume` loads and validates checkpoint (rejecting corrupted/interrupted saves with `errs.ErrInvalidState`), `RestoreModel` loads model state into a module, `RestoreOptimizer` loads optimizer state, `RestoreRNGState` reconstructs RNG state from seed + draw count, and `RestoreSchedulerState` returns scheduler step and learning rate. `CleanPartialCheckpoint` removes incomplete checkpoint files; `SaveResumePoint` saves all training state atomically.
- `training.Checkpoint.Validate` checks model non-nil, epoch/step non-negative, learning rate positive, and optimizer state length.

## Inference session runtime

- `inference.Session` manages inference request lifecycle with bounded concurrency: fixed worker count, bounded queue capacity, context cancellation, and safe concurrent `Submit`. Status transitions: `New` → `Running` → `Stopped` → `Closed`. `Start` begins workers; `Stop` stops admission and completes in-flight requests; `Close` cancels in-flight work and joins workers (idempotent).
- `Session.Submit(ctx, input)` returns a result channel. Requests are rejected when session is not `Running`, queue is full, or caller context is cancelled. Results carry `ID`, `Data`, and `Err`.
- `Session.Status` returns current lifecycle status; `Session.Stats` returns submitted/completed/failed/rejected/active request counts. All accessor methods are safe for concurrent callers and nil-receiver safe.
- `InferFunc` processes one request: receives context and input, returns result or error. Context cancellation is honored during inference.
- `inference.BatchSession` processes requests in batches: `BatchConfig` sets `MaxBatchSize`, `MaxWaitTime`, and `MaxPending`. `BatchInferFunc` processes multiple requests together. `BatchSession.Submit` returns a result channel; cancelled contexts are rejected before queueing. `BatchSession.Start`/`Stop`/`Close` follow the same lifecycle as `Session`.

## Serving and training resource requirements

### Serving resources
- `inference.Session` and `inference.BatchSession` each run a fixed number of worker goroutines (`maxWorkers`). Total goroutine count = workers + 1 (batch dispatcher for BatchSession).
- Queue capacity is bounded by `maxQueue`/`MaxPending`. Requests exceeding capacity are rejected immediately (no unbounded buffering).
- Each `Submit` allocates one result channel (buffered, capacity 1) and one `BatchRequest`/`func` closure. These are released after the result is sent.
- `Close` cancels the session context, closes the request channel, and joins all workers. Idempotent; safe to call multiple times.
- Memory usage per session is O(maxWorkers + maxQueue) for in-flight requests plus O(1) per submitted request for the result channel.

### Training resources
- `training.Trainer`/`OptimizerTrainer` run one training loop goroutine plus one worker per batch step (synchronous by default).
- `OptimizerTrainer` holds one `autograd.Tape` per training step; tapes are not shared across steps. Each tape stores graph nodes and gradient buffers for the step's computation graph.
- Checkpoint files are written atomically via temp file + rename. Temporary file size equals the serialized checkpoint size (model state + optimizer state + metadata).
- `ResumeManager` holds one open file handle during `Load`; no persistent file handles are retained after load completes.
- RNG state reconstruction in `RestoreRNGState` fast-forwards `RNGDrawCount` iterations, which is O(RNGDrawCount) time and O(1) memory.

### Generation

- `generation.Generator` performs autoregressive generation with KV cache: `Generate(ctx, promptIDs, stop)` produces tokens until `StopCondition` returns true. Supported stopping: `StopOnToken` (specific token IDs), `StopOnMaxTokens` (max token count), `CompositeStopCondition` (OR of multiple conditions).
- `KVCache` stores per-layer key/value tensors for efficient incremental generation: `Get(layer)`/`Set(layer, key, value)` access, `Len` returns current sequence length, `Reset` clears all layers, `Close` releases all tensors.
- `SamplingConfig` controls sampling behavior: `Temperature` (0 = greedy), `TopK` (top-k filtering), `TopP` (nucleus sampling), `RepetitionPenalty` (penalty for repeated tokens), `Seed` (RNG seed). All operations are deterministic given the same seed.
- `Generator.Sample` applies temperature scaling, top-k/top-p filtering, and softmax sampling. Repetition penalty reduces probability of previously generated tokens.

### SFT training

- `training.SFTTrainer` performs supervised fine-tuning for causal language models: `Train(ctx, samples)` runs supervised training with gradient accumulation and loss masking (only target tokens contribute to loss).
- `SFTConfig` configures training: `Epochs`, `LearningRate`, `GradientAccumulationSteps`, `MaxSeqLength` (truncation), `Packing` (sequence packing), `GradientClipNorm` (gradient clipping).
- `SFTForwardFn` is the model forward function: takes input token IDs tensor, returns logits variable.
- `SFTSample` contains `InputIDs` and `TargetIDs` for supervised training.
- Loss is computed as cross-entropy between model logits and target token IDs, masked to only include target positions.
- Gradient accumulation accumulates gradients over `GradientAccumulationSteps` steps before optimizer step.
- Gradient clipping via `GradientClipper` limits gradient norm when `GradientClipNorm > 0`.
- `tape.Backward(ctx, logitsVar)` performs backpropagation through the computation graph. `tape.ZeroGrad` clears gradients between accumulation cycles.

### DPO training

- `training.DPOTrainer` performs Direct Preference Optimization with policy and reference forward functions: `Train(ctx, samples)` processes `DPOSample` preference pairs and returns `*TrainResult`.
- `DPOSample` contains `PromptIDs`, `ChosenIDs`, and `RejectedIDs`. `DPOSConfig` configures `Epochs`, `LearningRate`, `Beta`, `MaxSeqLength`, `GradientAccumulationSteps`, and `GradientClipNorm`.
- DPO loss uses the log-probability ratio between policy and reference models: `loss = -log(sigmoid(beta * ((logp_pi(chosen)-logp_ref(chosen)) - (logp_pi(rejected)-logp_ref(rejected)))))`. Sequence log-probabilities are averaged over response token positions.
- Gradients are backpropagated through policy logits with `tape.BackwardWithGradient`; reference logits are used only for loss computation. Gradient clipping and accumulation follow training runtime contracts.

### Reward model training

- `training.RewardModel` wraps a base forwarder and optional value head to produce scalar reward scores. `RewardSample` contains `InputIDs` and optional `Score`; `RewardPair` contains `Chosen` and `Rejected` samples for pairwise preference learning.
- `RewardTrainer` trains a reward model with pairwise ranking loss: `loss = -log(sigmoid(r_chosen-r_rejected))`. `RewardTrainerConfig` configures epochs, learning rate, and gradient clipping.
- `RewardTrainer.EvaluateReward` reports pairwise preference accuracy on `[]RewardPair`; when explicit sample scores are present they can be used for evaluation, and model forward evaluation is used when the reward model forwarder is configured.
- Helper utilities `computeRewardLoss`, `sortRewardSamples`, `filterLowScoreSamples`, and `balanceRewardSamples` support preference-data preparation and evaluation.

### Native model container

- `interop.NativeKind` identifies the wrapped payload: `nn.StateDict` or `training.Checkpoint`. Unknown kinds fail with `errs.ErrInvalidArgument`.
- The native container writes magic `GOTMODEL`, an explicit `uint32` container version (currently `1`), a bounded JSON header, a SHA-256 digest of that header, and the payload. The header records payload kind, payload version, payload byte count, payload SHA-256, and bounded string metadata.
- `interop.MarshalNative`, `ParseNative`, `ReadNativeFile`, and `WriteNativeFile` apply `NativeLimits` before allocation. `ResourceLimitError` and `interop.IsResourceLimit` report breached file, header, payload, metadata-count and string limits.
- `ParseNative` rejects unknown container versions with `errs.ErrUnsupportedSerializationVersion` and digest mismatches with `interop.ErrIntegrityMismatch`. Digests detect corruption; they are not authentication.
- `MarshalNativeState`/`WriteNativeStateFile` wrap `nn.StateDict.MarshalBinary` with `NativeStatePayloadVersion = 1`; `NativeFile.StateDict` unwraps it after verifying the kind and version. `MarshalNativeCheckpoint`/`WriteNativeCheckpointFile` wrap `training.Checkpoint.MarshalBinary`, record the checkpoint's own version, and `NativeFile.Checkpoint` cross-checks wrapper and payload versions.
- Existing `nn.StateDict` and `training.Checkpoint` binary formats are unchanged. The container adds versioning and integrity metadata without invalidating existing files.

### ONNX importer

- `interop.ImportONNX` and `interop.ParseONNX` decode a protobuf `ModelProto` into `interop.ONNXModel`, a validated graph description. The importer does not execute the graph.
- Accepted IR versions are `7..10`; the default-domain opset must be `7..22`. Nodes must map to the operator matrix at that opset. The exported node status stays `experimental`; compatibility fixtures verify format mapping and do not promote it.
- The importer checks value references and graph outputs, rejects duplicate outputs, validates declared shapes and element counts, and enforces the rank and attribute restrictions recorded in `MODEL_INTEROP.md`.
- Initializers are decoded from `raw_data` or packed/unpacked typed repeated fields with explicit range checks. Float16 and bfloat16 initializers require `raw_data` so raw bit patterns are preserved.
- `interop.DefaultONNXLimits` bounds file bytes, nested messages, counts, dimensions, elements, strings and nesting depth. Breaches return `*interop.ResourceLimitError`, detectable with `interop.IsResourceLimit`.
- Malformed input returns `errs.ErrInvalidSerialization`, unsupported versions return `errs.ErrUnsupportedSerializationVersion`, unsupported operators/domains/constraints return `errs.ErrUnsupportedOperation`, and unsupported dtypes return `errs.ErrUnsupportedDType`. Accessors return defensive copies and `ONNXModel.Close` releases initializer tensors.

### ONNX exporter

- `interop.NewONNXModel`, `AddInput`, `AddOutput`, `AddValueInfo`, `SetInitializer` and `AddNode` build a validated `ONNXModel`. Mutators copy inputs, reject duplicate value names, and accept only operators, domains and dtypes declared in the compatibility matrix at the graph's opset.
- `interop.MarshalONNX` emits a `ModelProto` with the explicit IR version, sorted opset imports, nodes, initializers, intermediate value info, inputs and outputs. `interop.ExportONNX` writes the same bytes atomically.
- Initializers are written as little-endian `raw_data`; float16 and bfloat16 bits are preserved. Node attributes are emitted as typed `AttributeProto` fields.
- Emitted file and message sizes obey `ONNXLimits` and return `*interop.ResourceLimitError` on breach. A graph with no output fails with `errs.ErrInvalidSerialization`; an unknown operator or domain fails with `errs.ErrUnsupportedOperation`.
- Validation propagates dtype and rank-preserving shapes through node outputs so multi-node graphs can be exported and re-imported with their intermediate value information intact. Exported mappings remain `experimental`; compatibility fixtures do not promote registry entries.

### Interop verification fixtures

- Golden fixtures encode a Safetensors header/payload, a native container and an ONNX `TensorProto` with `float_data` directly from the format specifications. Parsing them does not use the package's own writers.
- Round-trip parity covers every supported dtype through Safetensors and every supported ONNX initializer dtype through `MarshalONNX`/`ParseONNX`, including float16 and bfloat16 bit patterns.
- Malformed cases cover truncated payloads, corrupted native digests, duplicate opsets and values, missing value types, out-of-range dimensions and duplicate node attributes.
- Every `ONNXLimits` field has a case that must return `*interop.ResourceLimitError`. `ONNXModel`, Safetensors and native writers keep their own existing limit and corruption tests.
- Status values remain `experimental`: these fixtures verify byte-level format behavior, not numerical parity for every declared operator. compatibility manifests and parity fixtures do not promote registry entries.

### Model interoperability compatibility boundary

- Support is a closed list taken from `interop.Operators`, `interop.DTypes` and `interop.HuggingFaceArchitectures`. Unknown operators, domains, opsets, attributes, architectures and dtypes are rejected; no graph rewriting or implicit conversion is performed.
- ONNX support is limited to IR `7..10`, default-domain opset `7..22`, and the mapped float32/float64 operators in `MODEL_INTEROP.md`. Control flow, custom/string/quantization operators, non-2D spatial ops, batched matmul, arbitrary-axis concat and the documented attribute restrictions remain unsupported.
- Hugging Face support is limited to bounded `config.json` and `generation_config.json` parsing for the experimental `llama`, `mistral` and `qwen2` config mappings. `bert` and `gpt2` are `planned` and rejected by `ValidateHuggingFaceArchitecture`. `ResolveHuggingFacePlan` returns dimensions and identifiers for existing `src/transformer` primitives; it does not load weights, construct full models or execute generation.
- Generation metadata maps declared numeric fields to `generation.SamplingConfig`; `do_sample` is recorded without an implicit greedy conversion. `StopCondition` uses EOS and `max_new_tokens`, while `max_length` is recorded but not treated as a generated-token limit because prompt length is not known. `num_return_sequences > 1` is rejected.
- Sharded Safetensors loading parses the closed `safetensors.index.json` subset (`SafetensorsIndexVersion = 1`): `metadata.total_size` and `weight_map` only, with duplicate/unknown-field, trailing-content, unsafe-shard-name and limit checks before allocation. `LoadSafetensorsWeights` processes sorted shards and sorted source names one shard at a time, accepts an explicit pure mapper (identity by default), and materializes tensors into a new `nn.StateDict`. Missing, unexpected, unmapped, duplicate and duplicate-target keys are reported as sorted diagnostics; strict mode fails with `interop.WeightKeyError`. Partial state is closed on every error path. No arbitrary weight-name translation, parameter binding or model construction is performed.
- Compatibility manifests use the closed `ManifestVersion = 1` subset: architecture, status, config, tokenizer, weights, dtypes, operations, parity and fixtures. `ParseModelCompatibilityManifest` rejects duplicate/unknown fields, trailing JSON, bad versions and values over `ManifestLimits`; validation resolves every dtype/operator through the global registries, requires sorted unique arrays and forbids a manifest status above the registry status. `VerifyManifestFixtures` requires parity/fixture agreement and checks safe basenames plus bounded SHA-256 digests, returning `interop.ErrIntegrityMismatch` on mismatch. Fixtures cover config, tokenizer assets, weights, dtype and declared ONNX operators; they are format parity evidence, not model execution, parameter binding or numerical equality claims.
- The direct Go workflow is documented in `GO_MODEL_WORKFLOWS.md`: manifest and fixture gate, config/generation parsing and plan resolution, tokenizer assets, sharded Safetensors materialization, Go tensor exchange through Safetensors/native containers, and ONNX graph build/import. No Python export script is required for those subsets; `pytorch_model.bin`, `*.pt` and `*.ckpt` have no reader here. The workflow stops at validated artifacts and named tensors; it does not build modules, bind weights, execute graphs or claim architecture support from a weight file. `bert`, `gpt2`, unregistered architectures and out-of-matrix operators stay unsupported.
- Unsupported dtype tokens are ONNX complex/string/float8, Safetensors float8, native complex and Hugging Face `auto` before resolution. Float16 and bfloat16 keep raw bits; compute conversion is explicit.
- Compatibility versions are explicit: matrix `2`, Hugging Face metadata subset `1`, sharded index subset `1`, manifest subset `1`, native container `1` (`nn.StateDict` payload `1`, `training.Checkpoint` payload `2`) and the ONNX IR/opset ranges. Safetensors uses a bounded JSON header with explicit offsets and no version field. The upstream Hugging Face, index and manifest JSON files do not carry those subset versions.
- Status transitions are `planned` to `experimental` to `supported`. `experimental` is not a stability promise; `supported` requires passing acceptance, promoting the registry entries and updating the compatibility manifest and parity fixtures in the same change. A manifest cannot claim a status above its architecture, dtype or operator registries. `unsupported` is a deliberate, actionable rejection.
- Error mapping is part of the contract: `errs.ErrUnsupportedOperation`, `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedSerializationVersion`, `errs.ErrInvalidSerialization`, `interop.ResourceLimitError`/`interop.IsResourceLimit`, `interop.ErrIntegrityMismatch`, `interop.WeightKeyError` and `errs.ErrInvalidArgument` cover unsupported features, bad versions, malformed input, limit breaches, digest mismatches, key diagnostics and invalid builder input. Hugging Face, index and manifest parsers reject duplicate/unknown fields, trailing JSON and non-finite numbers with the same mapping.
- Support is reported per architecture/config, tokenizer, weight format, dtype, inference path and tested platform. Loading a weight file alone does not claim model support. Digests detect corruption, not authenticity.
