package compute

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// transposeShapeOK memvalidasi permutasi Axes: panjang sama dengan rank,
// setiap sumbu muncul tepat sekali, dan shape output adalah permutasi input.
func transposeShapeOK(spec KernelSpec, inDims, outDims []int64) bool {
	if len(spec.Axes) != len(inDims) || len(outDims) != len(inDims) {
		return false
	}
	seen := make([]bool, len(inDims))
	for pos, axis := range spec.Axes {
		if axis < 0 || axis >= len(inDims) || seen[axis] {
			return false
		}
		seen[axis] = true
		if outDims[pos] != inDims[axis] {
			return false
		}
	}
	return true
}

func (b *ReferenceCPUBackend) executeTranspose(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased transpose output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	inDims := call.Inputs[0].Metadata.Shape().Dims()
	inStrides := call.Inputs[0].Metadata.Strides()
	outDims := out.Metadata.Shape().Dims()
	outStrides := out.Metadata.Strides()
	count, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(spec.DType)
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var inStack, outStack [8]int64
		inCoords, inHeap := scratchCoords(inStack[:], len(inDims))
		if inHeap != nil {
			defer putScratchCoords(inHeap)
		}
		outCoords, outHeap := scratchCoords(outStack[:], len(outDims))
		if outHeap != nil {
			defer putScratchCoords(outHeap)
		}
		inRaw := make([]byte, width)
		outRaw := make([]byte, width)
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			for pos, axis := range spec.Axes {
				inCoords[axis] = outCoords[pos]
			}
			value, err := readFloatAt(call.Inputs[0], inStrides, inCoords, spec.DType, inRaw)
			if err != nil {
				return err
			}
			encodeFloat(spec.DType, value, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *ReferenceCPUBackend) executeReshape(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased reshape output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	inDims := call.Inputs[0].Metadata.Shape().Dims()
	inStrides := call.Inputs[0].Metadata.Strides()
	outDims := out.Metadata.Shape().Dims()
	outStrides := out.Metadata.Strides()
	count, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(spec.DType)
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var inStack, outStack [8]int64
		inCoords, inHeap := scratchCoords(inStack[:], len(inDims))
		if inHeap != nil {
			defer putScratchCoords(inHeap)
		}
		outCoords, outHeap := scratchCoords(outStack[:], len(outDims))
		if outHeap != nil {
			defer putScratchCoords(outHeap)
		}
		inRaw := make([]byte, width)
		outRaw := make([]byte, width)
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(inDims, i, inCoords); err != nil {
				return err
			}
			elem := int64(0)
			for d, coord := range inCoords {
				elem += coord * inStrides[d]
			}
			value, err := readFloatElem(call.Inputs[0], elem, spec.DType, inRaw)
			if err != nil {
				return err
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			encodeFloat(spec.DType, value, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}
