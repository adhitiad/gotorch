package compute

import (
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Tolerance defines the acceptance budget |got-want| <= Abs + Rel*max(|got|, |want|).
// Both fields must be finite and non-negative.
//
// Per-backend accumulation order: the Pure Go reference accumulates in logical
// row-major order with float64 intermediates; the SIMD backend processes
// contiguous vector blocks and may reassociate reductions (multi-accumulator);
// the optional OpenBLAS adapter uses the vendor summation order. Budgets below
// are per operation and dtype and are shared across backends until differential
// evidence requires a different epsilon for one backend; no unmeasured
// per-backend epsilon is declared.
//
// Reduction contract (sum/mean/sum_axes/mean_axes): accumulation is float64
// for every supported storage dtype, in logical row-major order. The Pure Go
// reference accumulates sequentially per output element; the SIMD backend may
// reassociate (multi-accumulator), which is deterministic per build but not
// bitwise identical to the reference. Empty reductions: sum yields 0, mean of
// zero elements is rejected with ErrInvalidArgument. Budgets are the
// sum/mean/softmax group above.
type Tolerance struct {
	Abs float64
	Rel float64
}

// DefaultTolerance returns the documented comparison budget for an operation and dtype.
// Float16/BFloat16 memakai anggaran berbasis epsilon format (2^-10 dan 2^-7)
// karena hasil dibulatkan ke dtype storage setelah akumulasi float64.
func DefaultTolerance(operation string, dt dtype.DType) (Tolerance, bool) {
	if dt == dtype.Float16 || dt == dtype.BFloat16 {
		eps := 1.0 / 1024
		if dt == dtype.BFloat16 {
			eps = 1.0 / 128
		}
		switch operation {
		case OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter, OpTranspose, OpReshape:
			return Tolerance{Abs: 0, Rel: 0}, true
		case OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpAbs, OpMax, OpMin, OpGt, OpLt, OpEq:
			return Tolerance{Abs: 4 * eps, Rel: 8 * eps}, true
		case OpExp, OpLog, OpSqrt, OpSigmoid, OpTanh:
			return Tolerance{Abs: 8 * eps, Rel: 16 * eps}, true
		case OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax:
			return Tolerance{Abs: 16 * eps, Rel: 16 * eps}, true
		case OpMatMul, OpConv2D, OpFusedLayerNormMatMul:
			return Tolerance{Abs: 32 * eps, Rel: 32 * eps}, true
		case OpLayerNorm:
			return Tolerance{Abs: 16 * eps, Rel: 16 * eps}, true
		default:
			return Tolerance{}, false
		}
	}
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return Tolerance{}, false
	}
	switch operation {
	case OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpAbs, OpMax, OpMin, OpGt, OpLt, OpEq:
		if dt == dtype.Float32 {
			return Tolerance{Abs: 1e-6, Rel: 1e-5}, true
		}
		return Tolerance{Abs: 1e-12, Rel: 1e-10}, true
	case OpExp, OpLog, OpSqrt, OpSigmoid, OpTanh:
		if dt == dtype.Float32 {
			return Tolerance{Abs: 2e-6, Rel: 2e-5}, true
		}
		return Tolerance{Abs: 2e-12, Rel: 2e-10}, true
	case OpSum, OpMean, OpSumAxes, OpMeanAxes, OpSoftmax:
		if dt == dtype.Float32 {
			return Tolerance{Abs: 2e-5, Rel: 2e-5}, true
		}
		return Tolerance{Abs: 2e-11, Rel: 2e-10}, true
	case OpMatMul, OpConv2D, OpFusedMatMulRelu:
		if dt == dtype.Float32 {
			return Tolerance{Abs: 5e-5, Rel: 5e-5}, true
		}
		return Tolerance{Abs: 1e-10, Rel: 1e-9}, true
	case OpLayerNorm:
		// Normalisasi mereduksi sumbu fitur seperti softmax.
		if dt == dtype.Float32 {
			return Tolerance{Abs: 2e-5, Rel: 2e-5}, true
		}
		return Tolerance{Abs: 2e-11, Rel: 2e-10}, true
	case OpFusedLayerNormMatMul:
		// Normalisasi + matmul: akumulasi matmul mendominasi budget.
		if dt == dtype.Float32 {
			return Tolerance{Abs: 5e-5, Rel: 5e-5}, true
		}
		return Tolerance{Abs: 1e-10, Rel: 1e-9}, true
	case OpFusedAddRelu, OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain:
		// Komposisi elemenwise add/mul/relu: budget sama dengan add.
		if dt == dtype.Float32 {
			return Tolerance{Abs: 1e-6, Rel: 1e-5}, true
		}
		return Tolerance{Abs: 1e-12, Rel: 1e-10}, true
	case OpFusedAddSigmoid:
		// Sigmoid saturasi: budget yang sama dengan sigmoid.
		if dt == dtype.Float32 {
			return Tolerance{Abs: 2e-6, Rel: 2e-5}, true
		}
		return Tolerance{Abs: 2e-12, Rel: 2e-10}, true
	case OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter, OpTranspose, OpReshape:
		return Tolerance{Abs: 0, Rel: 0}, true
	default:
		return Tolerance{}, false
	}
}

// Valid reports whether both tolerance terms are finite and non-negative.
func (t Tolerance) Valid() bool {
	return !math.IsNaN(t.Abs) && !math.IsInf(t.Abs, 0) && t.Abs >= 0 &&
		!math.IsNaN(t.Rel) && !math.IsInf(t.Rel, 0) && t.Rel >= 0
}

// Close reports whether got and want satisfy this tolerance. NaNs compare equal only
// to NaNs; infinities compare equal only when their signs match.
func (t Tolerance) Close(got, want float64) bool {
	if !t.Valid() {
		return false
	}
	if math.IsNaN(got) || math.IsNaN(want) {
		return math.IsNaN(got) && math.IsNaN(want)
	}
	if math.IsInf(got, 0) || math.IsInf(want, 0) {
		return got == want
	}
	diff := math.Abs(got - want)
	scale := math.Max(math.Abs(got), math.Abs(want))
	return diff <= t.Abs+t.Rel*scale
}
