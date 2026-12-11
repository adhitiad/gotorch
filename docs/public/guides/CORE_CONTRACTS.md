# Core Contracts

These contracts define subsystem boundaries and implemented behavior for the packages listed below. Capability status is governed by the published compatibility matrices and the known limitations page, not by package presence alone.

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
- Callers must stop starting new work before closing the registry. `compute.Registry.Close` prevents new registration and dispatch, closes registered closable backends in reverse precedence order, waits for each backend's own `Close` synchronization to drain in-flight work, releases the registry's backend references, and aggregates the resulting errors. The scalar reference backend remains mandatory and is always registered last.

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

See the [compiler guide](COMPILER.md), [CPU compute guide](CPU_COMPUTE.md), and [known limitations](KNOWN_LIMITATIONS.md) for compiler and backend status.

## CPU compute

- `compute.Registry` dispatches to the first registered backend that supports the operation signature. Selection uses explicit kernel precedence (`KernelIdentity`: name, version, backend kind, precedence; lower wins, registration sequence breaks ties); the default registry assigns OpenBLAS 10, SIMD 20, Reference 30. Legacy `Register` assigns automatic increasing precedence preserving registration-order behavior.
- `compute.ReferenceCPUBackend` is the mandatory Pure Go scalar baseline. Per the CPU coverage matrix it executes the declared operation set at float16/bfloat16/float32/float64 contiguous (see the operator compatibility matrix in [COMPILER.md](COMPILER.md)); float16/bfloat16 and reductions accumulate in float64 with one round-to-nearest-even store.
- Reference kernels accept strided input metadata and require contiguous caller-owned outputs. Shape broadcasting is a graph/compiler contract handled above the kernel dispatch (kernels validate the concrete invocation shapes they receive); kernels do not allocate storage.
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

- `compiler.Graph` is a directed acyclic graph of `Node` and `Value` nodes. Every node and value has a stable, immutable ID (`NodeID`/`ValueID`) assigned at creation and never reused.
- `Graph.AddValue(dtype, shape)` creates a typed value and returns `(*Value, error)`. `Graph.AddNode(op, inputs...)` creates a node and automatically creates an output value. `Graph.Value(id)`, `Graph.Node(id)`, `Graph.Nodes()`, and `Graph.Values()` provide lookups.
- `Graph.Validate` checks: all node inputs reference existing values, all values are produced by at most one node, and the graph is a DAG (no cycles). It also enforces producer/consumer, multi-output, graph-output, and value-mark invariants: duplicate node outputs are rejected, `OpOutput` nodes are terminal with one input and one output, one value cannot be marked by two output nodes, and parameter marks must reference external inputs. `Graph.ValidateWithArity` additionally checks that every node respects its operator schema: arity, allowed dtypes, input/output dtype relationships, typed attributes, determinism, and alias constraints.
- `Graph.ValueKind(id)` derives `input`, `constant`, `parameter`, `temporary`, `output`, or `mutable-state`; `MarkParameter`/`MarkMutableState` set explicit marks that survive `Clone`. `Graph.Dump()` returns a deterministic debug dump without tensor payload. `Graph.Fingerprint()` returns a `sha256:` structural digest with canonical value numbering and constant payload excluded; it is order-sensitive and is not a serialized IR format.
- Compiler passes expose structured `PassMetadata` through a `PassRegistry`: ordering constraints are resolved topologically with registration order as the deterministic tie-breaker, and the built-in constraints reproduce the documented default order (`shape_propagation`, `constant_fold`, `common_subexpression_elimination`, `dead_code_elimination`, `layout_propagation`, `fusion`). `PassConfig.Preset` (`default`, `analysis-only`, `no-fusion`, `reference`) and `Disabled` select passes explicitly; unknown presets or disabled names fail before any pass runs. Fixpoint passes (constant fold, fusion) use a deterministic scan bound of initial node count + 1, transforms validate the graph at their exit boundaries, CSE canonicalizes only redundant `relu(relu(x))` chains (no floating-point reassociation), and layout scheduling preserves the relative order of side-effect nodes. `RunPipeline` is transactional (a failed pass restores the caller's original graph), and `RunPipelineWithReferenceClone` returns a pre-pipeline deep clone for differential execution.
- `InferNodeOutput(n)` infers the output dtype/shape for a node based on its op type and input values. Elementwise ops accept broadcast-compatible shapes (right-aligned) and infer the broadcast result shape; matmul accepts rank>=2 with broadcast batch dimensions; `sum`/`mean`/`sum_axes`/`mean_axes` reductions, `transpose`, exact-target `reshape`, NCHW `conv2d`, and `softmax` are registered with executable reference kernels on the dispatch path. `InferGraph(g)` walks the graph in topological order and infers the dtype/shape of every node output, returning a map from `ValueID` to `InferenceResult`. `AssignInferredOutputs(g)` runs `InferGraph` and writes the inferred dtype/shape back onto each node's output values. Graph values declare an explicit `Layout` (zero means the contiguous contract); non-contiguous layouts are rejected at validation, so callers materialize inputs before entering the graph. Per-operator executable status is defined by the compatibility matrix in [COMPILER.md](COMPILER.md).
- `ConstantFold(g)` folds constant operations: if all inputs to a node are constant values, the node is replaced with a constant node containing the computed result. The fold is repeated until no further changes occur, enabling chained folding.
- `EliminateDeadCode(g)` removes nodes that do not contribute to any output node. A node is live if it is an `Output` node or if its output is an input to a live node. All other nodes and their outputs are removed from the graph.
- `FuseGraph(g)` applies fusion repeatedly until no more fusions are possible. Fusion rules are defined by a pattern registry (`Add + Relu -> FusedAddRelu`, `Mul + Add -> FusedMulAdd`, `Add + Add -> FusedAddAdd`, `Mul + Mul -> FusedMulMul`, `Add + Mul -> FusedElementwiseChain`, `MatMul + Relu -> FusedMatMulRelu`), and `CheckFusionLegality` reports each legality dimension (pattern, fan-out, side effects, mutation/alias marks, dtype, shape, layout, synchronization, backend capability) explicitly. `DescribeFusionGroup` exposes a candidate group's internal nodes/values and external inputs/outputs with dtype, layout, device, and side-effect metadata. Selection is priority-ordered (elementwise/activation patterns before matmul+activation; no normalization patterns are registered), and reduction/transpose/synchronization/effect boundaries are retained by default-deny at both registry and legality level. Fused graph passes validation (valid types/shapes, acyclic). Fusion preserves topological execution order: the fused node is inserted at a dependency-derived position so consumers (e.g. `OpOutput`) execute after it. Executed fused ops dispatch once to fused reference kernels in `compute` — elementwise patterns without an intermediate tensor and matmul+relu with an in-kernel ReLU epilogue — so the historical decomposition-only path (including `fused_elementwise_chain`) is now fully executable on CPU. Execution steps carry `KernelMetadata` (pattern, dtype, shape/strides, alignment, device, workspace estimate, determinism, backend capability/coverage), `KernelInvocations()` projects the lowered plan without vendor binding, and `CPUExecutor` validates arguments and storage offsets before dispatch. Workspace is per-invocation kernel scratch with a lifetime of one dispatch (budgetable via `WithMaxWorkspaceBytes`); cancellation is cooperative at engine/executor/kernel chunk boundaries; synchronization is step completion in plan order; and `ExplainDispatch`/`ExplainStep` expose data-safe dispatch decisions without tensor values. Plan steps carry dependency/dependent/queue/side-effect scheduler metadata; `RunParallel` executes independent steps in bounded waves (plan `MaxWorkers` concurrent calls, side-effect order preserved, first failure cancels dependents), and `Explain()` includes the critical path and per-step backend fallback reasons.
- Differential testing (differential testing): compiled graph execution through `ExecutionEngine` must produce numerically equivalent results to an eager Pure Go reference for element-wise (add, mul, relu), matmul, chained, constant-valued, and fused-graph computations. Tolerances: absolute 1e-5, relative 1e-4 for float32.
- Benchmarks (benchmarks): compile cost (NewExecutionPlan, InferGraph, AssignInferredOutputs, ConstantFold, EliminateDeadCode, FuseGraph, full pipeline) and execution cost (ExecutionEngine.Run) are benchmarked separately so compile overhead can be measured independently from execution overhead.
- `compiler.MemoryPlan` assigns each value to an allocator slot; values whose live ranges do not overlap may share a slot only under the reuse rules in [COMPILER.md](COMPILER.md). `MemoryPlan.Validate` checks that no two simultaneously live values share an allocator slot; `MemoryPlan.MaxAllocators` returns the maximum number of simultaneously live allocators; `MemoryPlan.TotalBytes` returns the sum of all value sizes; `MemoryPlan.PeakBytes` returns an upper bound on concurrent memory usage. Compiler memory plans additionally require transitive-dependency ordering for slot reuse (safe under parallel scheduling), record per-value alignment/device/workspace compatibility, support explicit peak budgets via `NewMemoryPlanWithBudget`, and expose `ReleaseAfter` completion points per value. A `compiler.Session` integrates compile, execute, cancel, and close as a runtime component and records compile/dispatch/kernel/workspace/allocation metrics with separated compile, cold-start, warm-up, and steady-state timings; see [COMPILER.md](COMPILER.md).

## Training and inference runtime

- `training.Config` defines training parameters: epochs (positive), learning rate (positive), gradient clip norm (zero or negative = disabled), seed, and optional epoch timeout. `NewConfig` validates and applies defaults (seed = 42).
- `training.Trainer` runs the training loop: for each epoch, iterates batches via `TrainStep`, calls callbacks at train/epoch/batch boundaries, honors context cancellation, and returns `TrainResult` with epochs completed, final loss, per-epoch results, and total duration. A failed batch or epoch stops training and propagates the error.
- `training.Callback` defines lifecycle hooks: `OnTrainStart`, `OnTrainEnd`, `OnEpochStart`, `OnEpochEnd`, `OnBatchStart`, `OnBatchEnd`. `CallbackFunc` adapts a single function; `MultiCallback` combines multiple callbacks. Callbacks run synchronously on the run goroutine (a blocking callback blocks training; there is no per-hook timeout) and may safely query `State()`/`Progress()`; re-entering `Train`/`Run`/`Reset`/`Close` from a hook is rejected with `errs.ErrInvalidState`.
- Trainer lifecycle: `Trainer`, `TrainLoop`, `EvalLoop`, and `OptimizerTrainer` each expose `State()`, `Progress()`, `Reset()`, and `Close()`. States are `initialized`, `training`, `evaluating`, `checkpointing`, `completed`, `cancelled`, `failed`, and `closed` (`CanTransition` reports legal transitions and no state transitions to itself). A run may start only from `initialized` or a terminal state (`completed`/`cancelled`/`failed`); restart resets progress and replays from epoch 1 (exact mid-run resume is checkpoint territory). Concurrent runs, and runs after `Close`, are rejected with `errs.ErrInvalidState`; `Close` during an active run is rejected until the run is cancelled first. `Progress` snapshots epoch/batch/step counts. `TrainLoop`/`EvalLoop` accept an optional module (`WithTrainModule`/`WithEvalModule`); the module's previous train/eval mode is restored after the run, and `EvalLoop` metrics reset every run so deterministic steps reproduce identical losses. The `checkpointing` state is defined and transition-tested; mid-run checkpoint writing inside drivers is not claimed as a complete runtime feature.
- `training.TrainStep` processes one batch: forward, compute loss, backward, return loss. Gradient zeroing before backward is the step implementation's responsibility, except in `OptimizerTrainer`, which zeroes the tape before each step and then sequences clipping, optimizer step, and per-epoch scheduler step.
- `training.GradientClipper` (`NewGradientClipper` / `NewGradientClipperWithConfig`) applies, in order: finite-value rejection (`errs.ErrNonFiniteGradient`, with no gradient modified), global-norm clipping, then per-element value clipping. `ScaleGradients` and `CheckFiniteGradients` expose the same primitives to recipes that manage their own backward.
- Numerical training policies: `training.LossScaler` implements dynamic loss scaling (grow after a finite streak, halve and skip the optimizer step on non-finite gradients; its state is serializable). `OptimizerTrainer` integrates it (`WithLossScaler`) and exact gradient accumulation (`WithGradientAccumulationSteps`: accumulated tape gradients are averaged once at group end; a partial final group averages by its actual size), and steps can obtain the per-group `*nn.Context` via `NNContextFromContext`. SFT accumulation is exactly token-weighted (pre-backward seed scaling by masked-token count, normalized by the group token total); DPO/PPO accumulate uniform-mean per sample/pair via pre-backward seed scaling; DDP averages its accumulation window via gradient-sync post-scale, unscales by its `LossScaler` before synchronization, and reaches cross-rank consensus on skipped steps. Optimizer math is pinned by analytical fixtures in `optim` (SGD coupled decay, heavy-ball and as-implemented Nesterov formula; Adam/AdamW bias correction, epsilon placement, and coupled-vs-decoupled decay); optimizer state serialization is bit-exact version 1 and resumed-vs-uninterrupted trajectories agree within 1e-12 — see the `optim` package doc for formulas, tolerance, and migration policy. Mixed-precision execution remains gated on current compute dtype support: `training.PrecisionPolicy` is still a metadata-only hook because nn executes float32/float64 only.
- Training recipes: `training.RecipeConfig` is a validated unified configuration (epochs, learning rate, seed, batch size, optimizer/scheduler names with parameters, clipping, accumulation, loss scaling, periodic evaluation, early stopping with explicit `MetricDirection`, best-checkpoint path) with `BuildOptimizer`/`BuildScheduler` binding to `optim`. `MLPRegressor` trains a Linear→ReLU→Linear float64 regressor over a `data.DataLoader` (sample fields `x`/`y`); `TransformerRecipe` binds a loader to `[]SFTSample` via `CollectSFTSamples` (fields `input_ids`/`target_ids`) and trains a float32 `transformer.DecoderOnlyModel` through `SFTTrainer`. Both recipes step their scheduler at epoch end (so checkpoints capture post-step state identical to uninterrupted runs), support streaming evaluation (`EvaluateBatches`/`StreamingEvaluator`: sample/token-weighted, deterministic across repeated runs), early stopping (graceful `RequestStop` on lifecycle trainers; `errs.ErrEarlyStopping` on the SFT path), best-checkpoint saving on metric improvement, and full-state checkpoint/restore (model, optimizer, scheduler, sampler, RNG, progress) via the v3 checkpoint and `RestoreAll`. Published deterministic examples: `go run ./cmd/examples mlp` and `go run ./cmd/examples transformer`. DPO, reward-model, and PPO trainers remain separately gated capabilities and are not exposed by these recipes.
- RL/preference trainers are gated capabilities with declared limitations, not recipes: DPO uses per-token **mean** log-probabilities (not the classic sum), validates samples, rejects non-finite logits, and exposes `Metrics()` (loss, reward margin, log-ratio). Reward training uses the Bradley–Terry loss in stable softplus form with held-out `EvaluateReward` accuracy. PPO is single-pass on-policy (the ratio is 1 by construction; there is no multi-epoch reuse), its gradient includes the KL and entropy terms verified by finite differences, its value head is trained by the same optimizer step, and its KL coefficient adapts from measured epoch KL. Environment rollout and reward scoring stay outside the trainers behind the `PPOSample.Reward` adapter boundary. All three trainers' gradients are pinned by finite-difference reference tests.
- All training errors wrap `errs` sentinels and support `errors.Is`; nil receivers and nil context are rejected with `errs.ErrInvalidState` / `context.Canceled`.
- `training.Checkpoint` defines a stable checkpoint schema with magic `GOTCKPT0`, versioned format (current version 3), and atomic file save/load. A checkpoint stores: model state (`nn.StateDict`), optimizer state (encoded bytes), scheduler state (encoded `optim.StatefulScheduler` bytes plus legacy step + learning-rate scalars), sampler state (encoded `data.StatefulSampler` bytes, optional), distributed identity (run ID, rank, world size; zero world means single-process), epoch, step, learning rate, RNG seed, RNG draw count (primitive `rng.Generator` draws, so restore is exact for any mix of generator methods), and optional metadata. Format v3 appends a SHA-256 trailer over the payload, verified before any field is parsed; reads are bounded (256 MiB file cap, per-field caps). `Save` writes atomically via temp file in the same directory + sync + rename, cleaning the temp file on failure. Versions 1 and 2 remain readable as migration (new fields empty; scheduler restore falls back to the scalars); newer versions are rejected with `errs.ErrUnsupportedSerializationVersion`. `Checkpoint.Manifest()` summarizes version, progress, recorded components, integrity protection, and distributed identity.
- `distributed.DistributedCheckpoint` (current version 2) similarly appends a SHA-256 trailer and rejects trailing bytes; version 1 remains readable without checksum. `UnmarshalBinary` in both packages assigns the receiver only after full validation. `CheckpointManifest` (version 1) describes run/world/rank, shard layout and ranges, resumability, and recovery limits, and `LoadForResume` cross-checks checkpoint identity and shard lengths against it. A distributed sampler's state can be embedded in checkpoint metadata via `SetSamplerState`/`SamplerState`.
- `distributed.DDPTrainer` (and `NewDDPTrainerWithResources`) validates sampler identity (`DistributedSampler.Verify`) and, when the collective engine exposes it, cross-checks engine rank/world against the sampler (`errs.ErrInvalidDistributedID` on mismatch). Gradient weighting is explicit via `DDPConfig.GradientWeighting`: `GradientWeightingWorldAverage` (legacy sum/world-size with accumulation post-scale), `GradientWeightingSamples`, or `GradientWeightingTokens` (local gradients scaled by the window sample/token count, summed over ranks, normalized by the all-reduced total). Epochs advance the sampler deterministically (`SetEpoch`, idempotent base-seed semantics recorded in sampler checkpoint state v2). Ranks with shorter shards participate in empty windows so collective sequences stay aligned across ranks. Collectives are fail-fast with no automatic retry (sequence safety); a transport failure fails the step for restart-from-checkpoint recovery. The loss scaler unscales gradients before synchronization and reaches cross-rank consensus on skipped steps. See `DISTRIBUTED.md` for the multi-process evidence (weighted convergence, mutual-TLS transport, and worker-disconnect behavior; multi-host deployment remains unclaimed).
- Fault tolerance (`distributed`): failure detection is `WorkerManager.CheckStale` driven by `HeartbeatSupervisor`'s single bounded goroutine (timeout from `ResourceLimits.HeartbeatTimeout`); duplicate suppression is chunk-aware `MessageDedupe` wired into network-collective intake, while stale/out-of-window sequences fail the engine; collectives are fail-fast without automatic retry (recovery is checkpoint restart); terminal workers may rejoin only with identical identity (`Register`) and can be removed with `RemoveWorker`; coordinator restart is fresh `Membership`/`WorkerManager` re-registration under the same `WorldID`; `LoadAllShards` composes cross-rank checkpoint recovery with manifest-consistency enforcement. Elastic world-size changes remain explicitly unsupported (mismatched resume fails during validation).
- `training.ResumeManager` manages resume from checkpoint: `CheckpointExists` checks file presence, `Resume` loads and validates checkpoint (rejecting corrupted/interrupted saves with `errs.ErrInvalidState`), `RestoreModel` loads model state into a module (`nn.LoadStateDict` validates every entry before mutating any parameter), `RestoreOptimizer` loads optimizer state (SGD/Adam validation is likewise all-or-nothing before the state swap), `RestoreRNG` reconstructs an exact `rng.Generator` from seed + primitive draw count (`RestoreRNGState` keeps the legacy `*rand.Rand` Int63 fast-forward), `RestoreScheduler` applies full scheduler state or the legacy scalar fallback, and `RestoreSampler` applies recorded sampler state (explicitly unsupported-operation when absent). `RestoreAll` restores model, optimizer (including learning rate), scheduler, and sampler as one unit: it snapshots the components first and rolls back in reverse order on any failure. `CleanPartialCheckpoint` removes incomplete checkpoint files; `SaveResumePoint` saves all training state atomically.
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

- `generation.Generator` performs autoregressive generation with KV cache: `Generate(ctx, promptIDs, stop)` produces tokens until the stop condition returns true or the optional hard bound `MaxNewTokens` is reached. `GenerateStream` additionally invokes a per-token emit callback synchronously; an emit error aborts generation. Supported stopping: `StopOnToken` (specific token IDs), `StopOnMaxTokens` (max token count), `CompositeStopCondition` (OR of multiple conditions). A nil stop condition and invalid sampling configs are rejected explicitly. Context cancellation is honored between steps.
- `KVCache` stores per-layer key/value tensors with layout `[batch, sequence, ...]` (sequence at dimension 1): `Get`/`Set` access (Set takes ownership and closes previous tensors), `TrySet` with validation, `Append` concatenation along the sequence dimension with ownership transfer on success, `SliceRange` copied slices, `Len`/`LenAt` current sequence length, `Reset` clears all layers, `Close` releases all tensors. `NewKVCacheWithCapacity` bounds per-layer sequence length; appends beyond capacity fail without mutating stored tensors.
- `SamplingConfig` controls sampling behavior: `Temperature` (0 = greedy argmax, deterministic regardless of seed; positive values scale logits), `TopK` (exactly K tokens, index tie-break), `TopP` (smallest nucleus with cumulative mass at least `TopP`, crossing token included), `RepetitionPenalty` (penalty for repeated tokens, applied to logits before sampling), `Seed` (RNG seed; 0 at construction means 42). The same seed and the same logits sequence reproduce the same token sequence. Generation operates on a single sequence: logits with batch product greater than 1 are rejected.
- Constructed `transformer.DecoderOnlyModel`s expose an incremental KV-state forward (`ForwardWithKV` with a transactional per-layer `KVState`; TASK_30 T30.1): prefill fills the state, each decode step consumes only the new token with absolute RoPE/learned positions, and state changes commit only on full-step success. Bundle and GGUF generation compose it with `Generator`, mirror the state into `generation.KVCache` (reconstructing from prefix-seeded caches), and keep a full-context reference path for parity tests; custom `LoadedModel` implementations without KV state use an explicit full-recompute fallback with identical outputs. Cache parity is proven against the full forward on the same model (RoPE/GQA, learned-position, chunked-prefill and token-by-token fixtures) plus a contract fake LM. Legacy `Append` and the state/mirror concat copy the stored sequence on every step (measured by `BenchmarkKVCacheAppendStep`/`BenchmarkKVCacheSliceRange`). The opt-in block mode (`NewKVCacheWithBlockAllocator`, TASK_30 T30.2) stores KV in lease-backed tensor blocks from `KVBlockAllocator` instead: appends write only the delta plus at most one rewritten tail block, prefix snapshots share leases without copying, and `MaxBlocks`/memory budget are enforced before allocation. The remaining O(n) per-step copy is the attention-side materialization from transformer state; a paged-attention kernel is not yet implemented.
- Sampling applies temperature scaling, then top-k/top-p filtering, then a numerically stable softmax (maximum-subtracted); `GenerationResult.LogProb` is the log-probability under the final filtered distribution. Repetition penalty divides positive logits and multiplies negative logits of already-generated tokens by the penalty factor.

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
- `RewardTrainer.EvaluateReward` reports pairwise preference accuracy on `[]RewardPair`. When a reward model/forwarder is configured, scores always come from the model and forward/scalar errors are returned (there is no silent fallback to explicit sample scores); explicit scores are used only when no model forward is configured.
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
- Hugging Face support is the bounded experimental `llama`, `mistral` and `qwen2` subset: `config.json`/`generation_config.json` parsing (closed field policy, `HuggingFaceMetadataVersion = 1`), plan resolution for existing `src/transformer` primitives, and decoder-only Safetensors assembly (single-file and sharded) for the shared weight layout, with tokenizer integration and an executable gate for the pinned `tokenizer.json` pipeline. `bert` and `gpt2` are `planned` and rejected by `ValidateHuggingFaceArchitecture`. Exactly one real checkpoint is qualified (pinned SmolLM2-135M-Instruct, env-gated local run; see `MODEL_INTEROP.md`); config parsing alone still does not load weights or prove executability, and generation/training claims are separate.
- Generation metadata maps declared numeric fields to `generation.SamplingConfig`; `do_sample` is recorded without an implicit greedy conversion. `StopCondition` uses EOS and `max_new_tokens`, while `max_length` is recorded but not treated as a generated-token limit because prompt length is not known. `num_return_sequences > 1` is rejected.
- Sharded Safetensors loading parses the closed `safetensors.index.json` subset (`SafetensorsIndexVersion = 1`): `metadata.total_size` and `weight_map` only, with duplicate/unknown-field, trailing-content, unsafe-shard-name and limit checks before allocation. `LoadSafetensorsWeights` processes sorted shards and sorted source names one shard at a time, accepts an explicit pure mapper (identity by default), and materializes tensors into a new `nn.StateDict`. Missing, unexpected, unmapped, duplicate and duplicate-target keys are reported as sorted diagnostics; strict mode fails with `interop.WeightKeyError`. Partial state is closed on every error path. This loader performs no arbitrary weight-name translation, parameter binding or model construction; the declared decoder-only builder does that in a separate step.
- Compatibility manifests use the closed `ManifestVersion = 2` subset: architecture, status, config, tokenizer (including the optional `vocabulary_digest`), weights, dtypes, operations, parity and fixtures. `ParseModelCompatibilityManifest` rejects duplicate/unknown fields, trailing JSON, bad versions and values over `ManifestLimits`; validation resolves every dtype/operator through the global registries, requires sorted unique arrays and forbids a manifest status above the registry status. `VerifyManifestFixtures` requires parity/fixture agreement and checks safe basenames plus bounded SHA-256 digests, returning `interop.ErrIntegrityMismatch` on mismatch. Fixtures cover config, tokenizer assets, weights, dtype and declared ONNX operators; they are format parity evidence, not model execution, parameter binding or numerical equality claims.
- The direct Go workflow is documented in `GO_MODEL_WORKFLOWS.md`: manifest and fixture gate, config/generation parsing and plan resolution, tokenizer assets, sharded Safetensors materialization, Go tensor exchange through Safetensors/native containers, and ONNX graph build/import. No Python export script is required for those subsets; `pytorch_model.bin`, `*.pt` and `*.ckpt` have no reader here. For the declared decoder-only subset the workflow continues through the HF checkpoint entry points (layout resolution, strict/permissive binding, tokenizer-gated executable load) described in `MODEL_INTEROP.md`; outside that subset it stops at validated artifacts and named tensors and claims no architecture support from a weight file alone. `bert`, `gpt2`, unregistered architectures and out-of-matrix operators stay unsupported.
- Unsupported dtype tokens are ONNX complex/string/float8, Safetensors float8, native complex and Hugging Face `auto` before resolution. Float16 and bfloat16 keep raw bits; compute conversion is explicit.
- Compatibility versions are explicit: matrix `2`, Hugging Face metadata subset `1`, sharded index subset `1`, manifest subset `2`, artifact/tensor contract `1`, native container `1` (`nn.StateDict` payload `1`, `training.Checkpoint` payload `2`) and the ONNX IR/opset ranges. Safetensors uses a bounded JSON header with explicit offsets and no version field. The upstream Hugging Face, index and manifest JSON files do not carry those subset versions.
- Status transitions are `planned` to `experimental` to `supported`. `experimental` is not a stability promise; `supported` requires passing acceptance, promoting the registry entries and updating the compatibility manifest and parity fixtures in the same change. A manifest cannot claim a status above its architecture, dtype or operator registries. `unsupported` is a deliberate, actionable rejection.
- Error mapping is part of the contract: `errs.ErrUnsupportedOperation`, `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedSerializationVersion`, `errs.ErrInvalidSerialization`, `interop.ResourceLimitError`/`interop.IsResourceLimit`, `interop.ErrIntegrityMismatch`, `interop.WeightKeyError` and `errs.ErrInvalidArgument` cover unsupported features, bad versions, malformed input, limit breaches, digest mismatches, key diagnostics and invalid builder input. Hugging Face, index and manifest parsers reject duplicate/unknown fields, trailing JSON and non-finite numbers with the same mapping.
- Support is reported per architecture/config, tokenizer, weight format, dtype, inference path and tested platform. Loading a weight file alone does not claim model support. Digests detect corruption, not authenticity.
