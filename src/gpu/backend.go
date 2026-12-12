//go:build gotorch_gpu

package gpu

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GPUBackend mengimplementasikan compute.Backend untuk jalur referensi GPU
// host-memory yang opt-in. Backend ini tidak mengeksekusi kernel pada hardware
// GPU fisik; KernelSet menjalankan matematika referensi skalar pada buffer byte
// host yang dimiliki adapter.
type GPUBackend struct {
	kernels *KernelSet
}

// NewGPUBackend membuat backend referensi GPU host-memory. Hanya tersedia
// dengan build tag gotorch_gpu.
func NewGPUBackend() *GPUBackend {
	return &GPUBackend{kernels: NewKernelSet()}
}

// Name returns the backend identifier.
func (b *GPUBackend) Name() string { return "gpu-reference" }

// Kind returns the GPU backend kind.
func (b *GPUBackend) Kind() compute.BackendKind { return compute.BackendGPU }

// Supports reports whether this backend can execute the given kernel spec.
// It supports float32/float64 contiguous layouts for elementwise, reduction,
// and matmul operations.
func (b *GPUBackend) Supports(spec compute.KernelSpec, call compute.Invocation) bool {
	if (spec.DType != dtype.Float32 && spec.DType != dtype.Float64) ||
		spec.Layout != tensor.LayoutContiguous || len(call.Outputs) != 1 {
		return false
	}
	out := call.Outputs[0].Metadata
	if out.DType() != spec.DType || out.Layout() != tensor.LayoutContiguous {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType {
			return false
		}
	}
	switch spec.Operation {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv:
		return len(call.Inputs) == 2 && sameShape(call.Inputs[0].Metadata, call.Inputs[1].Metadata) && sameShape(call.Inputs[0].Metadata, out)
	case compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU:
		return len(call.Inputs) == 1 && sameShape(call.Inputs[0].Metadata, out)
	case compute.OpSum, compute.OpMean:
		return len(call.Inputs) == 1 && out.Shape().Rank() == 0
	case compute.OpMatMul:
		if len(call.Inputs) != 2 || call.Inputs[0].Metadata.Shape().Rank() != 2 || call.Inputs[1].Metadata.Shape().Rank() != 2 || out.Shape().Rank() != 2 {
			return false
		}
		a, b, c := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims(), out.Shape().Dims()
		return a[1] == b[0] && c[0] == a[0] && c[1] == b[1]
	default:
		return false
	}
}

// Execute menjalankan kernel referensi pada buffer DeviceTensor host-memory.
// Input dan output harus DeviceTensor (buffer adapter-owned), bukan memori
// perangkat GPU fisik. Metode ini menerjemahkan compute.Invocation ke KernelSet.
func (b *GPUBackend) Execute(ctx context.Context, spec compute.KernelSpec, call compute.Invocation) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !b.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}

	// Extract device buffers from arguments.
	// Inputs/outputs must be DeviceTensor instances.
	deviceInputs := make([]*DeviceTensor, len(call.Inputs))
	for i, arg := range call.Inputs {
		dt, ok := arg.Storage.(*DeviceTensor)
		if !ok {
			return fmt.Errorf("%w: GPU backend requires DeviceTensor storage for input %d", errs.ErrInvalidArgument, i)
		}
		deviceInputs[i] = dt
	}
	outDT, ok := call.Outputs[0].Storage.(*DeviceTensor)
	if !ok {
		return fmt.Errorf("%w: GPU backend requires DeviceTensor storage for output", errs.ErrInvalidArgument)
	}

	// Get shapes from metadata.
	inShapes := make([]shape.Shape, len(call.Inputs))
	for i, arg := range call.Inputs {
		inShapes[i] = arg.Metadata.Shape()
	}
	outShape := call.Outputs[0].Metadata.Shape()

	// Dispatch to KernelSet.
	switch spec.Operation {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv, compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU:
		var second *DeviceTensor
		var secondShape shape.Shape
		if len(deviceInputs) > 1 {
			second = deviceInputs[1]
			secondShape = inShapes[1]
		}
		return b.kernels.Elementwise(ctx, spec.Operation, spec.DType, deviceInputs[0], inShapes[0], second, secondShape, outDT, outShape)
	case compute.OpSum, compute.OpMean:
		return b.kernels.Reduce(ctx, spec.Operation, spec.DType, deviceInputs[0], inShapes[0], outDT, outShape)
	case compute.OpMatMul:
		return b.kernels.MatMul(ctx, spec.DType, deviceInputs[0], inShapes[0], deviceInputs[1], inShapes[1], outDT, outShape)
	default:
		return errs.ErrUnsupportedOperation
	}
}

func sameShape(a, b tensor.Metadata) bool { return a.Shape().Equal(b.Shape()) }
