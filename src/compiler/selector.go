package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BackendPreference is the preferred backend kind for execution. Lower values
// are preferred first. The default order is Reference -> SIMD -> BLAS.
type BackendPreference []compute.BackendKind

// DefaultBackendPreference returns the default backend preference order.
func DefaultBackendPreference() BackendPreference {
	return BackendPreference{
		compute.BackendReference,
		compute.BackendSIMD,
		compute.BackendBLAS,
	}
}

// KernelSelector selects the optimal backend kernel for each operation based on
// dtype/layout/backend compatibility and device placement. It is stateless and
// safe for concurrent calls after construction.
type KernelSelector struct {
	preference BackendPreference
}

// NewKernelSelector creates a kernel selector with the given backend preference.
// A nil or empty preference uses DefaultBackendPreference.
func NewKernelSelector(preference BackendPreference) *KernelSelector {
	if len(preference) == 0 {
		preference = DefaultBackendPreference()
	}
	return &KernelSelector{preference: preference}
}

// Select selects the best backend for the given kernel spec and device placement.
// It returns the first supported backend in preference order whose capabilities
// match the operation's dtype/layout and the target device.
func (s *KernelSelector) Select(spec compute.KernelSpec, device accelerator.Device) (compute.BackendKind, error) {
	if err := spec.Validate(); err != nil {
		return compute.BackendInvalid, err
	}
	for _, bk := range s.preference {
		if !bk.Valid() {
			continue
		}
		if s.supports(bk, spec, device) {
			return bk, nil
		}
	}
	return compute.BackendInvalid, fmt.Errorf("%w: no backend supports op=%q dtype=%v layout=%v on device=%v", errs.ErrUnsupportedBackend, spec.Operation, spec.DType, spec.Layout, device)
}

// supports reports whether backend bk can execute the given kernel spec on the target device.
// Selection is op-family-aware: graph markers and fused compiler ops stay on the
// reference path, while SIMD/BLAS only claim operations their kernels implement.
// Actual kernel dispatch still revalidates concrete shapes and storage.
func (s *KernelSelector) supports(bk compute.BackendKind, spec compute.KernelSpec, device accelerator.Device) bool {
	// GPU backend only available for non-CPU devices with gotorch_gpu build tag
	if bk == gpuBackendKind() {
		return device.Kind != accelerator.DeviceKindCPU &&
			(spec.DType == dtype.Float32 || spec.DType == dtype.Float64)
	}
	// Zero device (invalid) defaults to CPU for backward compatibility
	isCPU := device.Kind == accelerator.DeviceKindCPU || !device.Kind.Valid()
	if !isCPU {
		return false
	}
	op := OpType(spec.Operation)
	switch bk {
	case compute.BackendReference:
		// Reference is the portable compiler fallback for every registered op,
		// including placeholder/constant/output markers and fused ops.
		_, ok := LookupOpSchema(op)
		return ok
	case compute.BackendSIMD:
		return spec.Layout == tensor.LayoutContiguous && simdCompilerOp(op) && isFloatDType(spec.DType)
	case compute.BackendBLAS:
		return spec.Layout == tensor.LayoutContiguous && op == OpMatMul && isFloatDType(spec.DType)
	default:
		return false
	}
}

func isFloatDType(dt dtype.DType) bool {
	return dt == dtype.Float32 || dt == dtype.Float64
}

// simdCompilerOp lists compiler-visible operations with SIMD kernels. Graph
// markers and fused ops are intentionally absent: they are not SIMD kernels.
func simdCompilerOp(op OpType) bool {
	switch string(op) {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv,
		compute.OpNeg, compute.OpReLU, compute.OpExp, compute.OpLog,
		compute.OpSum, compute.OpMean, compute.OpMatMul:
		return true
	default:
		return false
	}
}
