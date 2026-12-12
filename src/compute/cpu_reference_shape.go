package compute

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func normalizeAxis(axis, rank int) (int, bool) {
	if rank < 0 {
		return 0, false
	}
	ax := axis
	if ax < 0 {
		ax = rank + ax
	}
	if ax < 0 || ax >= rank {
		return 0, false
	}
	return ax, true
}

func concatShapeOK(spec KernelSpec, call Invocation, out Argument) bool {
	if len(call.Inputs) < 1 || out.Metadata.Layout() != tensor.LayoutContiguous {
		return false
	}
	rank := call.Inputs[0].Metadata.Shape().Rank()
	if len(spec.Axes) != 1 {
		return false
	}
	ax, ok := normalizeAxis(spec.Axes[0], rank)
	if !ok {
		return false
	}
	var sum int64
	for i, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType || in.Metadata.Shape().Rank() != rank {
			return false
		}
		inDims := in.Metadata.Shape().Dims()
		outDims := out.Metadata.Shape().Dims()
		if len(outDims) != rank {
			return false
		}
		for d := 0; d < rank; d++ {
			if d == ax {
				continue
			}
			if inDims[d] != outDims[d] {
				return false
			}
		}
		sum += inDims[ax]
		if i > 0 && in.Metadata.DType() != call.Inputs[0].Metadata.DType() {
			return false
		}
	}
	return sum == out.Metadata.Shape().Dims()[ax]
}

func stackShapeOK(spec KernelSpec, call Invocation, out Argument) bool {
	if len(call.Inputs) < 1 || out.Metadata.Layout() != tensor.LayoutContiguous {
		return false
	}
	in0 := call.Inputs[0].Metadata
	rank := in0.Shape().Rank()
	if len(spec.Axes) != 1 {
		return false
	}
	ax, ok := normalizeAxis(spec.Axes[0], rank+1)
	if !ok || out.Metadata.Shape().Rank() != rank+1 {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.DType() != spec.DType || !sameShape(in.Metadata, in0) {
			return false
		}
	}
	outDims := out.Metadata.Shape().Dims()
	inDims := in0.Shape().Dims()
	if outDims[ax] != int64(len(call.Inputs)) {
		return false
	}
	oi := 0
	for i := 0; i < rank+1; i++ {
		if i == ax {
			continue
		}
		if outDims[i] != inDims[oi] {
			return false
		}
		oi++
	}
	return true
}

func splitShapeOK(spec KernelSpec, call Invocation) bool {
	if len(call.Inputs) != 1 || len(call.Outputs) < 1 {
		return false
	}
	in := call.Inputs[0]
	rank := in.Metadata.Shape().Rank()
	if len(spec.Axes) != 1 {
		return false
	}
	ax, ok := normalizeAxis(spec.Axes[0], rank)
	if !ok {
		return false
	}
	var sum int64
	for _, out := range call.Outputs {
		if out.Metadata.Layout() != tensor.LayoutContiguous || out.Metadata.DType() != spec.DType || out.Metadata.Shape().Rank() != rank {
			return false
		}
		inDims := in.Metadata.Shape().Dims()
		outDims := out.Metadata.Shape().Dims()
		for d := 0; d < rank; d++ {
			if d == ax {
				continue
			}
			if inDims[d] != outDims[d] {
				return false
			}
		}
		sum += outDims[ax]
	}
	return sum == in.Metadata.Shape().Dims()[ax]
}

func (b *ReferenceCPUBackend) executeConcat(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased concat output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	ax, _ := normalizeAxis(spec.Axes[0], out.Metadata.Shape().Rank())
	outDims := out.Metadata.Shape().Dims()
	var axisOffset int64
	for _, in := range call.Inputs {
		if err := b.copyAlongAxis(ctx, spec.DType, in, out, ax, axisOffset); err != nil {
			return err
		}
		axisOffset += in.Metadata.Shape().Dims()[ax]
	}
	_ = outDims
	return nil
}

func (b *ReferenceCPUBackend) executeStack(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased stack output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	ax, _ := normalizeAxis(spec.Axes[0], out.Metadata.Shape().Rank())
	for i, in := range call.Inputs {
		if err := b.copyIntoStack(ctx, spec.DType, in, out, ax, int64(i)); err != nil {
			return err
		}
	}
	return nil
}

func (b *ReferenceCPUBackend) executeSplit(ctx context.Context, spec KernelSpec, call Invocation) error {
	in := call.Inputs[0]
	for _, out := range call.Outputs {
		if storagesOverlap(out.Storage, in.Storage) {
			return fmt.Errorf("%w: in-place aliased split output is not supported; use separate output storage", errs.ErrInvalidArgument)
		}
	}
	ax, _ := normalizeAxis(spec.Axes[0], in.Metadata.Shape().Rank())
	var axisOffset int64
	for _, out := range call.Outputs {
		if err := b.copyFromSplit(ctx, spec.DType, in, out, ax, axisOffset); err != nil {
			return err
		}
		axisOffset += out.Metadata.Shape().Dims()[ax]
	}
	return nil
}

func (b *ReferenceCPUBackend) executeWhere(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased where output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	cond, x, y := call.Inputs[0], call.Inputs[1], call.Inputs[2]
	width := dtBytes(spec.DType)
	outDims := out.Metadata.Shape().Dims()
	condStrides, xStrides, yStrides, outStrides := cond.Metadata.Strides(), x.Metadata.Strides(), y.Metadata.Strides(), out.Metadata.Strides()
	condDims, xDims, yDims := cond.Metadata.Shape().Dims(), x.Metadata.Shape().Dims(), y.Metadata.Shape().Dims()
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var outCoordsStack [8]int64
		outCoords, heap := scratchCoords(outCoordsStack[:], len(outDims))
		if heap != nil {
			defer putScratchCoords(heap)
		}
		var cRawBuf, xRawBuf, yRawBuf, outRawBuf [8]byte
		cRaw, xRaw, yRaw, outRaw := cRawBuf[:width], xRawBuf[:width], yRawBuf[:width], outRawBuf[:width]
		for i := start; i < end; i++ {
			if i&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			cv, err := readFloatAt(cond, condStrides, outCoords[:len(condDims)], spec.DType, cRaw)
			if err != nil {
				return err
			}
			var val float64
			if cv != 0 {
				val, err = readFloatAt(x, xStrides, outCoords[:len(xDims)], spec.DType, xRaw)
			} else {
				val, err = readFloatAt(y, yStrides, outCoords[:len(yDims)], spec.DType, yRaw)
			}
			if err != nil {
				return err
			}
			encodeFloat(spec.DType, val, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *ReferenceCPUBackend) copyAlongAxis(ctx context.Context, dt dtype.DType, in, out Argument, axis int, outAxisOffset int64) error {
	inDims := in.Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	numel, err := in.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(dt)
	inStrides, outStrides := in.Metadata.Strides(), out.Metadata.Strides()
	var inCoordsStack, outCoordsStack [8]int64
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
	if outHeap != nil {
		defer putScratchCoords(outHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:width]
	for i := int64(0); i < numel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(inDims, i, inCoords); err != nil {
			return err
		}
		copy(outCoords, inCoords)
		outCoords[axis] += outAxisOffset
		v, err := readFloatAt(in, inStrides, inCoords, dt, raw)
		if err != nil {
			return err
		}
		encodeFloat(dt, v, raw)
		if err := writeFloatAt(out, outStrides, outCoords, raw); err != nil {
			return err
		}
	}
	return nil
}

func (b *ReferenceCPUBackend) copyIntoStack(ctx context.Context, dt dtype.DType, in, out Argument, axis int, axisIndex int64) error {
	inDims := in.Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	numel, err := in.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(dt)
	inStrides, outStrides := in.Metadata.Strides(), out.Metadata.Strides()
	var inCoordsStack, outCoordsStack [8]int64
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
	if outHeap != nil {
		defer putScratchCoords(outHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:width]
	for i := int64(0); i < numel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(inDims, i, inCoords); err != nil {
			return err
		}
		oi := 0
		for d := 0; d < len(outDims); d++ {
			if d == axis {
				outCoords[d] = axisIndex
			} else {
				outCoords[d] = inCoords[oi]
				oi++
			}
		}
		v, err := readFloatAt(in, inStrides, inCoords, dt, raw)
		if err != nil {
			return err
		}
		encodeFloat(dt, v, raw)
		if err := writeFloatAt(out, outStrides, outCoords, raw); err != nil {
			return err
		}
	}
	return nil
}

func (b *ReferenceCPUBackend) copyFromSplit(ctx context.Context, dt dtype.DType, in, out Argument, axis int, inAxisOffset int64) error {
	outDims := out.Metadata.Shape().Dims()
	numel, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(dt)
	inStrides, outStrides := in.Metadata.Strides(), out.Metadata.Strides()
	var inCoordsStack, outCoordsStack [8]int64
	inDims := in.Metadata.Shape().Dims()
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
	if outHeap != nil {
		defer putScratchCoords(outHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:width]
	for i := int64(0); i < numel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(outDims, i, outCoords); err != nil {
			return err
		}
		copy(inCoords, outCoords)
		inCoords[axis] += inAxisOffset
		v, err := readFloatAt(in, inStrides, inCoords, dt, raw)
		if err != nil {
			return err
		}
		encodeFloat(dt, v, raw)
		if err := writeFloatAt(out, outStrides, outCoords, raw); err != nil {
			return err
		}
	}
	return nil
}

func isIndexDType(dt dtype.DType) bool { return dt == dtype.Int32 || dt == dtype.Int64 }
