package compute

import (
	"context"
	"encoding/binary"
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

func readIndexAt(arg Argument, strides []int64, coords []int64) (int64, error) {
	elem := elementOffset(strides, coords)
	dt := arg.Metadata.DType()
	size, err := dt.Size()
	if err != nil {
		return 0, err
	}
	width := int(size)
	raw := make([]byte, width)
	offset, err := byteOffset(arg.Offset, elem, int64(width))
	if err != nil {
		return 0, err
	}
	n, err := arg.Storage.ReadAt(raw, offset)
	if err != nil {
		return 0, fmt.Errorf("compute read index: %w", err)
	}
	if n != width {
		return 0, errs.ErrInvalidState
	}
	if dt == dtype.Int32 {
		return int64(int32(binary.LittleEndian.Uint32(raw))), nil
	}
	return int64(binary.LittleEndian.Uint64(raw)), nil
}

func gatherShapeOK(spec KernelSpec, call Invocation, out Argument) bool {
	if len(call.Inputs) != 2 || len(spec.Axes) != 1 || out.Metadata.Layout() != tensor.LayoutContiguous {
		return false
	}
	data, idx := call.Inputs[0], call.Inputs[1]
	if data.Metadata.DType() != spec.DType || !isIndexDType(idx.Metadata.DType()) {
		return false
	}
	if data.Metadata.Shape().Rank() != idx.Metadata.Shape().Rank() || out.Metadata.Shape().Rank() != idx.Metadata.Shape().Rank() {
		return false
	}
	ax, ok := normalizeAxis(spec.Axes[0], data.Metadata.Shape().Rank())
	if !ok {
		return false
	}
	dDims, iDims, oDims := data.Metadata.Shape().Dims(), idx.Metadata.Shape().Dims(), out.Metadata.Shape().Dims()
	for d := range dDims {
		if d == ax {
			continue
		}
		if iDims[d] != dDims[d] || oDims[d] != iDims[d] {
			return false
		}
	}
	return oDims[ax] == iDims[ax]
}

func scatterShapeOK(spec KernelSpec, call Invocation, out Argument) bool {
	if len(call.Inputs) != 3 || len(spec.Axes) != 1 || out.Metadata.Layout() != tensor.LayoutContiguous {
		return false
	}
	data, idx, src := call.Inputs[0], call.Inputs[1], call.Inputs[2]
	if data.Metadata.DType() != spec.DType || src.Metadata.DType() != spec.DType || !isIndexDType(idx.Metadata.DType()) {
		return false
	}
	rank := data.Metadata.Shape().Rank()
	if idx.Metadata.Shape().Rank() != rank || src.Metadata.Shape().Rank() != rank || out.Metadata.Shape().Rank() != rank {
		return false
	}
	ax, ok := normalizeAxis(spec.Axes[0], rank)
	if !ok || !sameShape(out.Metadata, data.Metadata) {
		return false
	}
	dDims, iDims, sDims := data.Metadata.Shape().Dims(), idx.Metadata.Shape().Dims(), src.Metadata.Shape().Dims()
	for d := 0; d < rank; d++ {
		if iDims[d] != sDims[d] {
			return false
		}
		if d != ax && iDims[d] != dDims[d] {
			return false
		}
	}
	return true
}

func (b *ReferenceCPUBackend) executeGather(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	data, idx := call.Inputs[0], call.Inputs[1]
	ax, _ := normalizeAxis(spec.Axes[0], data.Metadata.Shape().Rank())
	numel, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	outDims := out.Metadata.Shape().Dims()
	dataDims := data.Metadata.Shape().Dims()
	dStrides, iStrides, oStrides := data.Metadata.Strides(), idx.Metadata.Strides(), out.Metadata.Strides()
	width := dtBytes(spec.DType)
	var oCoordsStack, dCoordsStack [8]int64
	oCoords, oHeap := scratchCoords(oCoordsStack[:], len(outDims))
	if oHeap != nil {
		defer putScratchCoords(oHeap)
	}
	dCoords, dHeap := scratchCoords(dCoordsStack[:], len(dataDims))
	if dHeap != nil {
		defer putScratchCoords(dHeap)
	}
	var rawBuf, outBuf [8]byte
	raw, outRaw := rawBuf[:width], outBuf[:width]
	for i := int64(0); i < numel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(outDims, i, oCoords); err != nil {
			return err
		}
		iv, err := readIndexAt(idx, iStrides, oCoords)
		if err != nil {
			return err
		}
		if iv < 0 {
			iv += dataDims[ax]
		}
		if iv < 0 || iv >= dataDims[ax] {
			return fmt.Errorf("%w: gather index out of bounds", errs.ErrOutOfBounds)
		}
		copy(dCoords, oCoords)
		dCoords[ax] = iv
		v, err := readFloatAt(data, dStrides, dCoords, spec.DType, raw)
		if err != nil {
			return err
		}
		encodeFloat(spec.DType, v, outRaw)
		if err := writeFloatAt(out, oStrides, oCoords, outRaw); err != nil {
			return err
		}
	}
	return nil
}

func (b *ReferenceCPUBackend) executeScatter(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	data, idx, src := call.Inputs[0], call.Inputs[1], call.Inputs[2]
	ax, _ := normalizeAxis(spec.Axes[0], data.Metadata.Shape().Rank())
	// copy data to out
	dataNumel, err := data.Metadata.Numel()
	if err != nil {
		return err
	}
	dataDims := data.Metadata.Shape().Dims()
	dStrides, oStrides := data.Metadata.Strides(), out.Metadata.Strides()
	width := dtBytes(spec.DType)
	var dCoordsStack [8]int64
	dCoords, dHeap := scratchCoords(dCoordsStack[:], len(dataDims))
	if dHeap != nil {
		defer putScratchCoords(dHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:width]
	for i := int64(0); i < dataNumel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(dataDims, i, dCoords); err != nil {
			return err
		}
		v, err := readFloatAt(data, dStrides, dCoords, spec.DType, raw)
		if err != nil {
			return err
		}
		encodeFloat(spec.DType, v, raw)
		if err := writeFloatAt(out, oStrides, dCoords, raw); err != nil {
			return err
		}
	}
	// scatter src
	idxNumel, err := idx.Metadata.Numel()
	if err != nil {
		return err
	}
	idxDims := idx.Metadata.Shape().Dims()
	iStrides, sStrides := idx.Metadata.Strides(), src.Metadata.Strides()
	var iCoordsStack, oCoordsStack [8]int64
	iCoords, iHeap := scratchCoords(iCoordsStack[:], len(idxDims))
	if iHeap != nil {
		defer putScratchCoords(iHeap)
	}
	oCoords, oHeap := scratchCoords(oCoordsStack[:], len(dataDims))
	if oHeap != nil {
		defer putScratchCoords(oHeap)
	}
	for i := int64(0); i < idxNumel; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(idxDims, i, iCoords); err != nil {
			return err
		}
		iv, err := readIndexAt(idx, iStrides, iCoords)
		if err != nil {
			return err
		}
		if iv < 0 {
			iv += dataDims[ax]
		}
		if iv < 0 || iv >= dataDims[ax] {
			return fmt.Errorf("%w: scatter index out of bounds", errs.ErrOutOfBounds)
		}
		copy(oCoords, iCoords)
		oCoords[ax] = iv
		v, err := readFloatAt(src, sStrides, iCoords, spec.DType, raw)
		if err != nil {
			return err
		}
		encodeFloat(spec.DType, v, raw)
		if err := writeFloatAt(out, oStrides, oCoords, raw); err != nil {
			return err
		}
	}
	return nil
}
