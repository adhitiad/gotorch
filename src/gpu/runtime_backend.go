//go:build gotorch_gpu

package gpu

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// RuntimeBackend mengeksekusi kernel melalui Runtime vendor/fisik. Backend ini
// hanya valid jika Runtime benar-benar menjalankan operasi pada perangkat nyata.
// Tes kontrak dapat memakai runtime uji, tetapi itu bukan bukti hardware fisik.
type RuntimeBackend struct {
	runtime Runtime
	device  accelerator.Device
}

func NewRuntimeBackend(runtime Runtime, device accelerator.Device) (*RuntimeBackend, error) {
	if runtime == nil {
		return nil, fmt.Errorf("%w: runtime is required", errs.ErrInvalidArgument)
	}
	if err := device.Validate(); err != nil {
		return nil, err
	}
	if device.Kind != accelerator.DeviceKindGPU {
		return nil, fmt.Errorf("%w: runtime backend requires GPU device, got %s", errs.ErrInvalidArgument, device.Kind)
	}
	return &RuntimeBackend{runtime: runtime, device: device}, nil
}

func (b *RuntimeBackend) Name() string              { return b.runtime.Name() }
func (b *RuntimeBackend) Kind() compute.BackendKind { return compute.BackendGPU }

func (b *RuntimeBackend) Supports(spec compute.KernelSpec, call compute.Invocation) bool {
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
		if len(call.Inputs) != 2 {
			return false
		}
		a, c := call.Inputs[0].Metadata.Shape().Dims(), call.Outputs[0].Metadata.Shape().Dims()
		bdims := call.Inputs[1].Metadata.Shape().Dims()
		return len(a) == 2 && len(bdims) == 2 && len(c) == 2 && a[1] == bdims[0] && c[0] == a[0] && c[1] == bdims[1]
	default:
		return false
	}
}

func (b *RuntimeBackend) Execute(ctx context.Context, spec compute.KernelSpec, call compute.Invocation) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !b.Supports(spec, call) {
		return errs.ErrUnsupportedBackend
	}
	getBuf := func(arg compute.Argument) (DeviceBuffer, error) {
		buf, ok := arg.Storage.(DeviceBuffer)
		if !ok {
			return nil, fmt.Errorf("%w: runtime backend requires DeviceBuffer storage", errs.ErrInvalidArgument)
		}
		if !buf.Device().Equal(b.device) {
			return nil, fmt.Errorf("%w: buffer device %s does not match runtime device %s", errs.ErrInvalidArgument, buf.Device(), b.device)
		}
		return buf, nil
	}
	out, err := getBuf(call.Outputs[0])
	if err != nil {
		return err
	}
	stream, err := b.runtime.NewStream(ctx, b.device)
	if err != nil {
		return err
	}
	defer stream.Close()
	switch spec.Operation {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv:
		a, err := getBuf(call.Inputs[0])
		if err != nil {
			return err
		}
		bb, err := getBuf(call.Inputs[1])
		if err != nil {
			return err
		}
		n, err := call.Outputs[0].Metadata.Shape().Numel()
		if err != nil {
			return err
		}
		if err := b.runtime.LaunchElementwise(ctx, stream, spec.Operation, spec.DType, a, bb, out, n); err != nil {
			return err
		}
	case compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU:
		a, err := getBuf(call.Inputs[0])
		if err != nil {
			return err
		}
		n, err := call.Outputs[0].Metadata.Shape().Numel()
		if err != nil {
			return err
		}
		if err := b.runtime.LaunchElementwise(ctx, stream, spec.Operation, spec.DType, a, nil, out, n); err != nil {
			return err
		}
	case compute.OpSum, compute.OpMean:
		a, err := getBuf(call.Inputs[0])
		if err != nil {
			return err
		}
		n, err := call.Inputs[0].Metadata.Shape().Numel()
		if err != nil {
			return err
		}
		if err := b.runtime.LaunchReduce(ctx, stream, spec.Operation, spec.DType, a, out, n); err != nil {
			return err
		}
	case compute.OpMatMul:
		a, err := getBuf(call.Inputs[0])
		if err != nil {
			return err
		}
		bb, err := getBuf(call.Inputs[1])
		if err != nil {
			return err
		}
		ad, bd := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims()
		if err := b.runtime.LaunchMatMul(ctx, stream, spec.DType, a, bb, out, ad[0], bd[1], ad[1]); err != nil {
			return err
		}
	default:
		return errs.ErrUnsupportedOperation
	}
	return stream.Synchronize(ctx)
}

func (b *RuntimeBackend) Close() error {
	if b == nil || b.runtime == nil {
		return nil
	}
	return b.runtime.Close()
}
