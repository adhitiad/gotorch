package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"reflect"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
	if span, direct := directAt(arg, offset, width); direct {
		raw = span
	} else if n, err := arg.Storage.ReadAt(raw, offset); err != nil {
		return 0, fmt.Errorf("compute read index: %w", err)
	} else if n != width {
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
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased gather output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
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
	// Scatter menyalin data ke out lebih dulu, jadi out yang beralias data
	// dengan metadata identik adalah salinan identitas yang aman; alias
	// ke idx/src (dibaca selama fase scatter) selalu korup dan ditolak.
	if storagesOverlap(out.Storage, idx.Storage) || storagesOverlap(out.Storage, src.Storage) {
		return fmt.Errorf("%w: in-place aliased scatter output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	if storagesOverlap(out.Storage, data.Storage) {
		sameMeta := out.Offset == data.Offset &&
			out.Metadata.DType() == data.Metadata.DType() &&
			equalDims(out.Metadata.Shape().Dims(), data.Metadata.Shape().Dims()) &&
			reflect.DeepEqual(out.Metadata.Strides(), data.Metadata.Strides())
		if !sameMeta {
			return fmt.Errorf("%w: in-place aliased scatter output is not supported; use a separate output storage", errs.ErrInvalidArgument)
		}
	}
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
