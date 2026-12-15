# TASK 48 — T48.1: Native float32/float64 Reference Loops for add/sub/mul

> **Status:** implemented and locally verified 2026-12-15 on Windows AMD64
> (Ryzen 5 5600G, Zen3, Go 1.27.4). Not a clean-tree T48.5 rerun; no
> pass verdict claimed here. Kernel-only A/B and bit-identity differential
> tests pass locally.

## 1. Change

`src/compute/staged_elementwise_typed.go` — `executeElementwiseSameShapeTyped`
Float32 branch: add/sub/mul now computes directly in native float32
(`elementwiseFloat32`) instead of promoting each operand to float64,
calling `elementwiseFloat`, and rounding back to float32. Float64 branch
already computes natively in float64 via `elementwiseFloat`; no change
needed there. Div and all unary ops (neg/relu/exp/log/…) remain on the
float64-promoted generic path as fallback.

`src/compute/staged_reference.go` — added `elementwiseFloat32` (native
float32 add/sub/mul only) alongside existing `elementwiseFloat`
(float64-promoted shared semantics).

## 2. Double-rounding analysis (bit-identity proof)

### Float32 add/sub/mul via float64 promotion vs native float32

For two float32 operands `a` and `b` (24-bit mantissa including implicit
leading bit):

- **Addition/subtraction**: the exact mathematical result `a ± b` needs at
  most 25 bits of mantissa (one extra bit for carry/borrow). float64 has a
  53-bit mantissa, so `float64(a) ± float64(b)` is **exact** — no rounding
  occurs at the float64 step. Rounding that exact float64 value to float32
  produces the correctly rounded float32 result, which is identical to
  direct `float32(a) ± float32(b)` hardware computation. **Bit-identical.**

- **Multiplication**: the exact product of two 24-bit mantissa values needs
  at most 48 bits. float64 (53-bit mantissa) holds it exactly.
  `float64(a) * float64(b)` is exact; rounding to float32 gives the
  correctly rounded float32 product, identical to direct
  `float32(a) * float32(b)`. **Bit-identical.**

Conclusion: for float32 add/sub/mul, the old float64-promoted path and the
new native float32 loop produce **bit-identical results**. The native loop
is kept for clarity and to avoid per-element float64 conversion overhead.

### Float32 div — excluded

`float64(a) / float64(b)` may not be exact: the exact quotient of two
24-bit-mantissa values can require more than 53 bits. The float64 division
already rounds once; rounding that already-rounded result to float32 is
**double rounding**, which may differ from direct `float32(a) / float32(b)`.
Div is therefore **excluded** from the native float32 loop and remains on
the float64-promoted path until separately justified.

### Float64 add/sub/mul

Already native in `elementwiseFloat` (float64 arithmetic throughout, no
promotion). No double-rounding concern; bit-identity with direct
float64 hardware computation is immediate.

## 3. Fallback contract

- Native float32 loop: only for `OpAdd`, `OpSub`, `OpMul` with
  `dtype.Float32`, same-shape contiguous inputs, direct output span,
  count >= 1024 (same gate as `executeElementwiseSameShapeTyped`).
- Native float64 path: already used for all float64 elementwise ops in
  `executeElementwiseSameShapeTyped` via `elementwiseFloat`.
- All other dtypes, all other ops (including div), and any case where the
  typed view is unavailable fall back to the float64-promoted generic path
  (`executeElementwiseContiguous` byte-level loop or
  `executeElementwiseGeneric` strided loop).

## 4. Tests

`src/compute/t48_reference_native_test.go`:
- `TestT48ReferenceNativeFloat32AddSubMulBitIdentical` — reference backend
  Execute for float32 add/sub/mul vs pure Go scalar float32 arithmetic;
  demands bit-identical (`math.Float32bits` equality) across sizes,
  tails, misaligned offsets, and non-direct (hidden) storage.
- `TestT48ReferenceNativeFloat64AddSubMulBitIdentical` — same for float64.
- `TestT48ReferenceFloat32DivNotBitIdenticalClaim` — float32 div produces
  correct results (within default tolerance) but makes no bit-identity
  claim against the float64-promoted path.

## 5. Boundaries / not done

- No SIMD build tag required: tests exercise the Pure Go reference
  backend, available on all builds.
- No new `src/` package (per TASK_48 §4 scope boundary).
- No version/tag/release changes.
- No performance claim: native float32 loops are a correctness/clarity
  change; materiality evidence is under T48.5 clean-tree re-qualification.
