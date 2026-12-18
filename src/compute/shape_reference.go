package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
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
	// Fast path: reshape tidak mengubah elemen, hanya bentuk. Bila kedua sisi
	// kontigu, satu salinan byte mentah sudah benar dan bit-identik untuk dtype
	// yang sama (lebih cepat dari decode/encode per elemen).
	if call.Inputs[0].Metadata.Layout() == tensor.LayoutContiguous &&
		out.Metadata.Layout() == tensor.LayoutContiguous && count > 0 {
		if width <= 0 || count > math.MaxInt64/int64(width) {
			return errs.ErrShapeOverflow
		}
		length := count * int64(width)
		buf := make([]byte, length)
		if span, ok := directSpan(call.Inputs[0], length); ok {
			copy(buf, span)
		} else if n, readErr := call.Inputs[0].Storage.ReadAt(buf, call.Inputs[0].Offset); readErr != nil || int64(n) != length {
			if readErr != nil {
				return readErr
			}
			return errs.ErrInvalidState
		}
		if span, ok := directSpan(out, length); ok {
			copy(span, buf)
			return nil
		}
		if n, writeErr := out.Storage.WriteAt(buf, out.Offset); writeErr != nil || int64(n) != length {
			if writeErr != nil {
				return writeErr
			}
			return errs.ErrInvalidState
		}
		return nil
	}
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
