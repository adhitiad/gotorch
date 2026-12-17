//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func executeConv2DSIMD(ctx context.Context, spec KernelSpec, call Invocation, workers int) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	params, ok := normalizeConvParams(spec)
	if !ok {
		return errs.ErrInvalidArgument
	}
	xDims := call.Inputs[0].Metadata.Shape().Dims()
	wDims := call.Inputs[1].Metadata.Shape().Dims()
	outDims := call.Outputs[0].Metadata.Shape().Dims()
	xCount, err := call.Inputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	wCount, err := call.Inputs[1].Metadata.Numel()
	if err != nil {
		return err
	}
	pad := [2]int64{params.padding[0], params.padding[1]}
	if spec.DType == dtype.Float32 {
		x, err := readSIMDFloat32(call.Inputs[0], xCount)
		if err != nil {
			return err
		}
		w, err := readSIMDFloat32(call.Inputs[1], wCount)
		if err != nil {
			return err
		}
		out := make([]float32, count)
		if err := simdConv2DFloat32(ctx, x, w, out, xDims, wDims, outDims, pad, params.groups, workers); err != nil {
			return err
		}
		return writeSIMDFloat32(call.Outputs[0], out)
	}
	x, err := readSIMDFloat64(call.Inputs[0], xCount)
	if err != nil {
		return err
	}
	w, err := readSIMDFloat64(call.Inputs[1], wCount)
	if err != nil {
		return err
	}
	out := make([]float64, count)
	if err := simdConv2DFloat64(ctx, x, w, out, xDims, wDims, outDims, pad, params.groups, workers); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], out)
}

// executeStridedReductionFloat64 adalah pasangan float64 dari
// executeStridedReductionFloat32.
