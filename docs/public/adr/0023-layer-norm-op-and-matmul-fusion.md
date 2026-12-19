# ADR-0023: First-class layer_norm IR op and layer_norm+matmul fusion

- Status: Accepted
- Date: 2026-12-19

## Context

Layer normalization existed only as a composition of primitive graph ops
(`mean_axes`, `sub`, `mul`, `add`, `sqrt`, `div`) produced by
`nncompile.Builder.LayerNorm`. The compiler's fusion engine combines adjacent
nodes pairwise from a pattern registry, so a composed normalization has no
single node that a normalization+projection pattern could match, and every
primitive dispatch materializes an intermediate tensor.

The documented `nncompile` lowering contract specifies the composed
LayerNorm/RMSNorm semantics with eager association order, so replacing that
lowering is a contract change, not an implementation detail. This ADR therefore
adds the normalization op and its fusion additively at the IR/compute level and
leaves the existing `nncompile` lowering unchanged.

## Constraints

- The IR is static-shape and contiguous-layout only; ops declare dtype/shape
  contracts through `OpSchema` and are checked by `ValidateWithArity`/
  `ValidateSemantics` before planning.
- Fusion must preserve observable behavior: single fan-out of the internal
  value, matching dtype/layout, no side effects, no mutation/alias of the
  internal value, and a registered reference kernel for every decomposed op.
- A fused kernel must produce the same values as executing its decomposition
  through storage: the normalized intermediate is rounded to the storage dtype
  before the projection accumulates.
- Pure Go is the correctness reference; no SIMD/BLAS coverage is claimed for
  the new ops.

## Decision

1. Register `layer_norm` as a first-class compiler IR op (`OpLayerNorm`) with
   three inputs (`x`, `gamma`, `beta`) and one output, all of the same float
   dtype (float16/bfloat16/float32/float64). `gamma`/`beta` are rank-1 with
   length equal to the last dimension of `x`; the output has the dtype and
   shape of `x`. A required `epsilon` float64 attribute must be positive and
   finite.
2. Register the fused op `fused_layer_norm_matmul`
   (`FusedLayerNormMatMul`) and the pairwise pattern
   `layer_norm + matmul -> fused_layer_norm_matmul`. The pattern is legal only
   for rank-2 `x` `[rows, features]`, rank-2 weight `[features, out]`,
   rank-1 `gamma`/`beta` `[features]`, a single consumer of the normalization
   output, matching dtype and contiguous layout, and the normalization output
   as the first matmul input.
3. Carry `epsilon` from the `layer_norm` node into the fused node attribute set
   (`FuseNodes` previously copied only `fused_ops`).
4. Implement Pure Go reference kernels in `compute` for `layer_norm` and
   `fused_layer_norm_matmul`, declare reference coverage and numerical
   tolerances, and dispatch both through `CPUExecutor` and `RunEager`.
5. Keep `nncompile.Builder.LayerNorm` composed. The first-class op is
   available to graphs that construct it directly; changing the documented
   lowering contract is a separate decision that would need its own
   documentation update.

## Alternatives

- Replace the `nncompile` LayerNorm lowering with the first-class op: deferred.
  It would change a documented lowering contract and its association-order
  parity evidence; the documented contract keeps the composed lowering.
- Fuse primitive `mean_axes`/`sub`/... chains into a normalization pattern:
  rejected. The pattern engine is pairwise and a normalization spans many
  nodes with reduction boundaries, so the match would be fragile and would
  duplicate semantics already expressible as one op.
- Allow fusion for batched (rank>2) inputs: rejected for now. The reference
  fused kernel is specified for rank-2 only; extending it later is additive.
- Keep `epsilon` only on the original node and read it through the graph when
  executing the fused node: rejected. The fused step carries its own
  `KernelSpec`; a copied attribute keeps the step self-contained and makes the
  plan identity include the epsilon value.

## Consequences

- `RegisteredOps` grows by two (`layer_norm`, `fused_layer_norm_matmul`), the
  default fusion pattern registry grows by one, and the compatibility matrix
  documents both rows.
- Graphs that use the first-class op can fuse normalization with a projection
  into one dispatch; graphs using the composed lowering are unaffected.
- `compute.KernelSpec` gains an `Epsilon` field (additive; zero means "unset"
  for non-normalization ops). Normalization kernels reject non-positive or
  non-finite epsilon.
- The fused kernel is reference-only: no SIMD/BLAS claim is made, and no
  speedup is claimed without measurement.

## Security impact

`epsilon` is validated (positive, finite) at IR validation and again at kernel
`Supports`; shapes and ranks are validated before any allocation, and the fused
kernel only accepts rank-2 `x`/weight with matching features. The kernel reads
inputs through the existing strided argument validation (`ValidateKernelArguments`
checks metadata, storage offsets and byte spans) and never retains borrowed
storage. No new untrusted-input surface is introduced.

## Compatibility and migration

Additive operator registration is backward compatible under the documented IR
versioning rule (`IRVersion` stays 1). Existing graphs are unaffected; the
`KernelSpec` field addition is source-compatible for keyed literals. `fused_ops`
metadata continues to list the original ops, and `epsilon` is an ordinary
typed attribute that serializes through the existing Graph IR attribute
whitelist.

## Validation evidence

- `TestLayerNormMatMulFusionPreservesOutputAndEpsilon` (compiler): fusion of
  `layer_norm + matmul` keeps eager and compiled outputs equal for float64 and
  float32 across shapes and epsilons, and the fused node carries the same
  `epsilon` and `fused_ops` attributes with four inputs.
- `TestLayerNormMatMulFusionRejections` and
  `TestLayerNormMatMulFusionGraphContract` (compiler): rank-3, feature
  mismatch, dtype mismatch, fan-out, and invalid epsilon are rejected; missing
  epsilon, invalid gamma/beta, and a manually built rank-3 fused node fail
  validation.
- `TestReferenceLayerNormParity` and
  `TestReferenceFusedLayerNormMatMulMatchesUnfused` (compute): the reference
  kernels match an independent eager formula, and the fused kernel matches
  `layer_norm` followed by `matmul` for several `[rows, features] x
  [features, out]` shapes, epsilons and float32/float64.
- `TestReferenceNormSupportsRejects` (compute): backend `Supports` rejects
  dtype mismatch, feature mismatch, rank-3 input, and invalid epsilon.
- Benchmarks (AMD Ryzen 5 5600G, Go 1.27.4, windows/amd64, GOMAXPROCS=12,
  float64 `[64,128] x [128,64]`, epsilon 1e-5, median of 5): fused
  668,516 ns/op, 71,089 B/op, 26 allocs/op versus unfused (layer_norm then
  matmul) 732,863 ns/op, 20,528 B/op, 30 allocs/op. About 8.8% lower latency
  at this size, with higher transient bytes because the fused kernel stages
  the weight once; no broader speedup is claimed.
