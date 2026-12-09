package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// executeElementwise memilih jalur contiguous terstage bila semua layout
// contiguous (decode sekali per elemen, tulis sekali per elemen output);
// selain itu memakai jalur generik strided.
func (b *ReferenceCPUBackend) executeElementwise(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	contiguous := out.Metadata.Layout() == tensor.LayoutContiguous
	if contiguous {
		for _, in := range call.Inputs {
			if in.Metadata.Layout() != tensor.LayoutContiguous {
				contiguous = false
				break
			}
		}
	}
	if contiguous {
		return b.executeElementwiseContiguous(ctx, spec, call, out, count)
	}
	return b.executeElementwiseGeneric(ctx, spec, call, out, count)
}

func (b *ReferenceCPUBackend) executeElementwiseGeneric(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	width := dtBytes(spec.DType)
	in0Dims := call.Inputs[0].Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	in0Strides := call.Inputs[0].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	isBinary := len(call.Inputs) == 2
	var in1Dims []int64
	var in1Strides []int64
	if isBinary {
		in1Dims = call.Inputs[1].Metadata.Shape().Dims()
		in1Strides = call.Inputs[1].Metadata.Strides()
	}
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var outCoordsStack [8]int64
		outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
		if outHeap != nil {
			defer putScratchCoords(outHeap)
		}
		var in0RawBuf, in1RawBuf, outRawBuf [8]byte
		in0Raw := in0RawBuf[:width]
		outRaw := outRawBuf[:width]
		var in1Raw []byte
		if isBinary {
			in1Raw = in1RawBuf[:width]
		}
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			in0Elem, err := broadcastInputIndex(outCoords, in0Dims, in0Strides)
			if err != nil {
				return err
			}
			x, err := readFloatElem(call.Inputs[0], in0Elem, spec.DType, in0Raw)
			if err != nil {
				return err
			}
			var z float64
			if isBinary {
				in1Elem, err := broadcastInputIndex(outCoords, in1Dims, in1Strides)
				if err != nil {
					return err
				}
				zz, err := readFloatElem(call.Inputs[1], in1Elem, spec.DType, in1Raw)
				if err != nil {
					return err
				}
				z = zz
			}
			y := elementwiseFloat(spec.Operation, x, z, isBinary)
			encodeFloat(spec.DType, y, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *ReferenceCPUBackend) executeReduction(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	n, _ := call.Inputs[0].Metadata.Numel()
	// Jalur terstage contiguous (T28.3): baca input sekali ke slice float64
	// lalu jumlahkan sekuensial dalam urutan row-major yang sama persis
	// dengan loop generik per elemen di bawah, sehingga hasil bit-sama.
	// Kegagalan staging jatuh kembali ke loop generik.
	if call.Inputs[0].Metadata.Layout() == tensor.LayoutContiguous {
		if vals, ok := readStageFloats(call.Inputs[0], spec.DType); ok {
			stagedTotal := float64(0)
			for i, x := range vals {
				if i&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				stagedTotal += x
			}
			if spec.Operation == OpMean {
				if n == 0 {
					return fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
				}
				stagedTotal /= float64(n)
			}
			return writeFloat(out, 0, spec.DType, stagedTotal)
		}
	}
	var total float64
	inDims := call.Inputs[0].Metadata.Shape().Dims()
	inStrides := call.Inputs[0].Metadata.Strides()
	var inCoordsStack [8]int64
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	var rawBuf [8]byte
	raw := rawBuf[:dtBytes(spec.DType)]
	for i := int64(0); i < n; i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(inDims, i, inCoords); err != nil {
			return err
		}
		x, err := readFloatAt(call.Inputs[0], inStrides, inCoords, spec.DType, raw)
		if err != nil {
			return err
		}
		total += x
	}
	if spec.Operation == OpMean {
		if n == 0 {
			return fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
		}
		total /= float64(n)
	}
	return writeFloat(out, 0, spec.DType, total)
}

func (b *ReferenceCPUBackend) executeReduceAxes(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	in := call.Inputs[0]
	inDims := in.Metadata.Shape().Dims()
	normAxes, ok := normalizeAxes(spec.Axes, len(inDims))
	if !ok {
		return fmt.Errorf("%w: invalid reduction axes", errs.ErrInvalidArgument)
	}
	outShape, ok := reduceAxesShape(inDims, spec.Axes, spec.KeepDims)
	if !ok || !equalDims(outShape, out.Metadata.Shape().Dims()) {
		return errs.ErrUnsupportedBackend
	}
	outNumel, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	inNumel, err := in.Metadata.Numel()
	if err != nil {
		return err
	}
	if spec.Operation == OpMeanAxes {
		den := int64(1)
		for _, ax := range normAxes {
			den *= inDims[ax]
		}
		if den == 0 {
			return fmt.Errorf("%w: mean reduction over empty tensor", errs.ErrInvalidArgument)
		}
	}
	acc := make([]float64, outNumel)
	counts := make([]int64, outNumel)
	inStrides := in.Metadata.Strides()
	reduced := make(map[int]bool, len(normAxes))
	for _, ax := range normAxes {
		reduced[ax] = true
	}
	var inCoordsStack [8]int64
	inCoords, inHeap := scratchCoords(inCoordsStack[:], len(inDims))
	if inHeap != nil {
		defer putScratchCoords(inHeap)
	}
	var inRawBuf [8]byte
	inRaw := inRawBuf[:dtBytes(spec.DType)]
	for li := int64(0); li < inNumel; li++ {
		if li&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := linearToCoords(inDims, li, inCoords); err != nil {
			return err
		}
		v, err := readFloatAt(in, inStrides, inCoords, spec.DType, inRaw)
		if err != nil {
			return err
		}
		oi := int64(0)
		outDimIdx := 0
		for d := 0; d < len(inDims); d++ {
			if reduced[d] {
				if spec.KeepDims {
					outDimIdx++
				}
				continue
			}
			if outDimIdx < len(outShape) {
				// row-major linear index in output
				stride := int64(1)
				for k := outDimIdx + 1; k < len(outShape); k++ {
					stride *= outShape[k]
				}
				oi += inCoords[d] * stride
			}
			outDimIdx++
		}
		acc[oi] += v
		counts[oi]++
	}
	outStrides := out.Metadata.Strides()
	outCoords := make([]int64, len(outShape))
	var outRawBuf [8]byte
	outRaw := outRawBuf[:dtBytes(spec.DType)]
	for i := int64(0); i < outNumel; i++ {
		val := acc[i]
		if spec.Operation == OpMeanAxes {
			if counts[i] == 0 {
				return fmt.Errorf("%w: mean reduction over empty tensor", errs.ErrInvalidArgument)
			}
			val /= float64(counts[i])
		}
		if err := linearToCoords(outShape, i, outCoords); err != nil {
			return err
		}
		encodeFloat(spec.DType, val, outRaw)
		if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
			return err
		}
	}
	return nil
}

func (b *ReferenceCPUBackend) executeMatMul(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if call.Inputs[0].Metadata.Shape().Rank() != 2 || call.Inputs[1].Metadata.Shape().Rank() != 2 {
		return b.executeBatchedMatMul(ctx, spec, call, out, false)
	}
	return b.executeMatMulImpl(ctx, spec, call, out, false)
}

// matMulShapeOK memvalidasi shape matmul rank>=2 dengan broadcast batch:
// dimensi dalam terakhir harus cocok dan dimensi batch harus
// broadcast-compatible, dengan output [batch..., M, N].
func matMulShapeOK(a, b, out []int64) bool {
	if len(a) < 2 || len(b) < 2 || len(out) < 2 {
		return false
	}
	if a[len(a)-1] != b[len(b)-2] {
		return false
	}
	batchOut, ok := broadcastShapeDims(a[:len(a)-2], b[:len(b)-2])
	if !ok {
		return false
	}
	want := make([]int64, 0, len(batchOut)+2)
	want = append(want, batchOut...)
	want = append(want, a[len(a)-2], b[len(b)-1])
	return equalDims(want, out)
}

// executeFusedMatMulRelu menjalankan matmul dengan epilog relu pada setiap
// elemen output dalam kernel yang sama (semantik relu reference yang sama:
// nilai NaN dipertahankan, nilai positif dipertahankan, sisanya nol).
func (b *ReferenceCPUBackend) executeFusedMatMulRelu(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	if call.Inputs[0].Metadata.Shape().Rank() != 2 || call.Inputs[1].Metadata.Shape().Rank() != 2 {
		return b.executeBatchedMatMul(ctx, spec, call, out, true)
	}
	return b.executeMatMulImpl(ctx, spec, call, out, true)
}

// executeBatchedMatMul menjalankan matmul rank>=3 per batch broadcast.
// Urutan akumulasi dalam satu elemen output tetap serial per dimensi-k
// yang sama seperti jalur rank-2, sehingga hasil batched identik per batch.
func (b *ReferenceCPUBackend) executeBatchedMatMul(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	aDims := call.Inputs[0].Metadata.Shape().Dims()
	bDims := call.Inputs[1].Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	aStrides := call.Inputs[0].Metadata.Strides()
	bStrides := call.Inputs[1].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	width := dtBytes(spec.DType)
	batchDims := outDims[:len(outDims)-2]
	batchCount := int64(1)
	for _, d := range batchDims {
		batchCount *= d
	}
	rows := aDims[len(aDims)-2]
	cols := bDims[len(bDims)-1]
	inner := aDims[len(aDims)-1]
	return b.parallelFor(ctx, batchCount, func(start, end int64) error {
		aRaw := make([]byte, width)
		bRaw := make([]byte, width)
		outRaw := make([]byte, width)
		aCoords := make([]int64, len(aDims))
		bCoords := make([]int64, len(bDims))
		outCoords := make([]int64, len(outDims))
		acc := make([]float64, cols)
		for batchIdx := start; batchIdx < end; batchIdx++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			rem := batchIdx
			for d := len(batchDims) - 1; d >= 0; d-- {
				outCoords[d] = rem % batchDims[d]
				rem /= batchDims[d]
			}
			mapBatchCoords(outCoords[:len(batchDims)], batchDims, aDims[:len(aDims)-2], aCoords)
			mapBatchCoords(outCoords[:len(batchDims)], batchDims, bDims[:len(bDims)-2], bCoords)
			for row := int64(0); row < rows; row++ {
				for i := range acc {
					acc[i] = 0
				}
				aCoords[len(aCoords)-2] = row
				for kk := int64(0); kk < inner; kk++ {
					if kk&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					aCoords[len(aCoords)-1] = kk
					bCoords[len(bCoords)-2] = kk
					x, err := readFloatAt(call.Inputs[0], aStrides, aCoords, spec.DType, aRaw)
					if err != nil {
						return err
					}
					for col := int64(0); col < cols; col++ {
						bCoords[len(bCoords)-1] = col
						y, err := readFloatAt(call.Inputs[1], bStrides, bCoords, spec.DType, bRaw)
						if err != nil {
							return err
						}
						acc[col] += x * y
					}
				}
				outCoords[len(outCoords)-2] = row
				for col := int64(0); col < cols; col++ {
					outCoords[len(outCoords)-1] = col
					value := acc[col]
					if applyRelu {
						value = reluFloat64(value)
					}
					encodeFloat(spec.DType, value, outRaw)
					if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
						return err
					}
				}
			}
		}
		return nil
	})
}

// mapBatchCoords memetakan koordinat batch output ke koordinat batch input
// dengan broadcast right-aligned (dimensi input 1 selalu memakai 0).
func mapBatchCoords(outBatchCoords, outBatchDims, inBatchDims, dst []int64) {
	offset := len(outBatchDims) - len(inBatchDims)
	for i, d := range inBatchDims {
		if d == 1 {
			dst[i] = 0
		} else {
			dst[i] = outBatchCoords[offset+i]
		}
	}
}

// executeMatMulImpl memilih jalur contiguous terstage dengan blocking
// baris bila semua layout contiguous; selain itu jalur generik strided.
func (b *ReferenceCPUBackend) executeMatMulImpl(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	if matMulAllContiguous(call, out) {
		return b.executeMatMulContiguous(ctx, spec, call, out, applyRelu)
	}
	return b.executeMatMulGeneric(ctx, spec, call, out, applyRelu)
}

func (b *ReferenceCPUBackend) executeMatMulGeneric(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	aDims, bDims := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims()
	aStrides := call.Inputs[0].Metadata.Strides()
	bStrides := call.Inputs[1].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	width := dtBytes(spec.DType)
	nCols := bDims[1]
	nK := aDims[1]
	return b.parallelFor(ctx, aDims[0], func(rowStart, rowEnd int64) error {
		var aRawBuf, bRawBuf, outRawBuf [8]byte
		aRaw := aRawBuf[:width]
		bRaw := bRawBuf[:width]
		outRaw := outRawBuf[:width]
		aCoords := [2]int64{}
		bCoords := [2]int64{}
		outCoords := [2]int64{}
		acc := make([]float64, nCols)
		for row := rowStart; row < rowEnd; row++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for i := range acc {
				acc[i] = 0
			}
			aCoords[0] = row
			for k := int64(0); k < nK; k++ {
				if k&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				aCoords[1] = k
				bCoords[0] = k
				x, err := readFloatAt(call.Inputs[0], aStrides, aCoords[:], spec.DType, aRaw)
				if err != nil {
					return err
				}
				for col := int64(0); col < nCols; col++ {
					bCoords[1] = col
					y, err := readFloatAt(call.Inputs[1], bStrides, bCoords[:], spec.DType, bRaw)
					if err != nil {
						return err
					}
					acc[col] += x * y
				}
			}
			outCoords[0] = row
			for col := int64(0); col < nCols; col++ {
				outCoords[1] = col
				value := acc[col]
				if applyRelu {
					value = reluFloat64(value)
				}
				encodeFloat(spec.DType, value, outRaw)
				if err := writeFloatAt(out, outStrides, outCoords[:], outRaw); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

func sameShape(a, b tensor.Metadata) bool { return a.Shape().Equal(b.Shape()) }

func equalDims(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func broadcastShapeDims(left, right []int64) ([]int64, bool) {
	lRank, rRank := len(left), len(right)
	outRank := lRank
	if rRank > outRank {
		outRank = rRank
	}
	out := make([]int64, outRank)
	for i := 0; i < outRank; i++ {
		ld, rd := int64(1), int64(1)
		if i < lRank {
			ld = left[lRank-1-i]
		}
		if i < rRank {
			rd = right[rRank-1-i]
		}
		switch {
		case ld == rd:
			out[outRank-1-i] = ld
		case ld == 1:
			out[outRank-1-i] = rd
		case rd == 1:
			out[outRank-1-i] = ld
		default:
			return nil, false
		}
	}
	return out, true
}

func broadcastInputIndex(outCoords, inDims, inStrides []int64) (int64, error) {
	var idx int64
	inRank := len(inDims)
	outRank := len(outCoords)
	for i := 0; i < outRank; i++ {
		inAxis := i - (outRank - inRank)
		if inAxis < 0 {
			continue
		}
		d := inDims[inAxis]
		c := outCoords[i]
		if d == 1 {
			continue
		}
		if c < 0 || c >= d {
			return 0, errs.ErrOutOfBounds
		}
		idx += c * inStrides[inAxis]
	}
	return idx, nil
}

func normalizeAxes(axes []int, rank int) ([]int, bool) {
	if rank < 0 {
		return nil, false
	}
	if len(axes) == 0 {
		out := make([]int, rank)
		for i := 0; i < rank; i++ {
			out[i] = i
		}
		return out, true
	}
	seen := make(map[int]bool, len(axes))
	out := make([]int, 0, len(axes))
	for _, a := range axes {
		ax := a
		if ax < 0 {
			ax = rank + ax
		}
		if ax < 0 || ax >= rank || seen[ax] {
			return nil, false
		}
		seen[ax] = true
		out = append(out, ax)
	}
	return out, true
}

func reduceAxesShape(shape []int64, axes []int, keepDims bool) ([]int64, bool) {
	normAxes, ok := normalizeAxes(axes, len(shape))
	if !ok {
		return nil, false
	}
	reduced := make(map[int]bool, len(normAxes))
	for _, a := range normAxes {
		reduced[a] = true
	}
	out := make([]int64, 0, len(shape))
	for i, d := range shape {
		if reduced[i] {
			if keepDims {
				out = append(out, 1)
			}
			continue
		}
		out = append(out, d)
	}
	return out, true
}

func readFloat(arg Argument, linear int64, dt dtype.DType) (float64, error) {
	var coordsStack [8]int64
	coords, heap := scratchCoords(coordsStack[:], arg.Metadata.Shape().Rank())
	if heap != nil {
		defer putScratchCoords(heap)
	}
	dims := arg.Metadata.Shape().Dims()
	if err := linearToCoords(dims, linear, coords); err != nil {
		return 0, err
	}
	strides := arg.Metadata.Strides()
	var raw [8]byte
	return readFloatAt(arg, strides, coords, dt, raw[:dtBytes(dt)])
}

func readFloatAt(arg Argument, strides []int64, coords []int64, dt dtype.DType, raw []byte) (float64, error) {
	elem := elementOffset(strides, coords)
	offset, err := byteOffset(arg.Offset, elem, int64(len(raw)))
	if err != nil {
		return 0, err
	}
	n, err := arg.Storage.ReadAt(raw, offset)
	if err != nil {
		return 0, fmt.Errorf("compute read: %w", err)
	}
	if n != len(raw) {
		return 0, errs.ErrInvalidState
	}
	return decodeFloat(dt, raw)
}

func readFloatElem(arg Argument, elem int64, dt dtype.DType, raw []byte) (float64, error) {
	offset, err := byteOffset(arg.Offset, elem, int64(len(raw)))
	if err != nil {
		return 0, err
	}
	n, err := arg.Storage.ReadAt(raw, offset)
	if err != nil {
		return 0, fmt.Errorf("compute read: %w", err)
	}
	if n != len(raw) {
		return 0, errs.ErrInvalidState
	}
	return decodeFloat(dt, raw)
}

// decodeFloat mengubah byte storage menjadi float64 sesuai dtype numerik.
func decodeFloat(dt dtype.DType, raw []byte) (float64, error) {
	switch dt {
	case dtype.Float16:
		return float64(tensor.Float16BitsToFloat32(tensor.Float16Bits(binary.LittleEndian.Uint16(raw)))), nil
	case dtype.BFloat16:
		return float64(tensor.BFloat16BitsToFloat32(tensor.BFloat16Bits(binary.LittleEndian.Uint16(raw)))), nil
	case dtype.Float32:
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(raw))), nil
	case dtype.Float64:
		return math.Float64frombits(binary.LittleEndian.Uint64(raw)), nil
	default:
		return 0, fmt.Errorf("%w: reference compute dtype %s", errs.ErrUnsupportedDType, dt)
	}
}

// encodeFloat menulis nilai ke byte storage dengan pembulatan ke dtype target.
func encodeFloat(dt dtype.DType, value float64, raw []byte) {
	switch dt {
	case dtype.Float16:
		binary.LittleEndian.PutUint16(raw, uint16(tensor.Float32ToFloat16Bits(float32(value))))
	case dtype.BFloat16:
		binary.LittleEndian.PutUint16(raw, uint16(tensor.Float32ToBFloat16Bits(float32(value))))
	case dtype.Float32:
		binary.LittleEndian.PutUint32(raw, math.Float32bits(float32(value)))
	default:
		binary.LittleEndian.PutUint64(raw, math.Float64bits(value))
	}
}

func writeFloat(arg Argument, linear int64, dt dtype.DType, value float64) error {
	var coordsStack [8]int64
	coords, heap := scratchCoords(coordsStack[:], arg.Metadata.Shape().Rank())
	if heap != nil {
		defer putScratchCoords(heap)
	}
	dims := arg.Metadata.Shape().Dims()
	if err := linearToCoords(dims, linear, coords); err != nil {
		return err
	}
	strides := arg.Metadata.Strides()
	var rawBuf [8]byte
	raw := rawBuf[:dtBytes(dt)]
	encodeFloat(dt, value, raw)
	return writeFloatAt(arg, strides, coords, raw)
}

func writeFloatAt(arg Argument, strides []int64, coords []int64, raw []byte) error {
	elem := elementOffset(strides, coords)
	offset, err := byteOffset(arg.Offset, elem, int64(len(raw)))
	if err != nil {
		return err
	}
	n, err := arg.Storage.WriteAt(raw, offset)
	if err != nil {
		return fmt.Errorf("compute write: %w", err)
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

func elementOffset(strides []int64, coords []int64) int64 {
	var offset int64
	for axis, index := range coords {
		offset += index * strides[axis]
	}
	return offset
}

func dtBytes(dt dtype.DType) int {
	switch dt {
	case dtype.Float16, dtype.BFloat16:
		return 2
	case dtype.Float32:
		return 4
	default:
		return 8
	}
}

func linearToCoords(dims []int64, linear int64, coords []int64) error {
	remaining := linear
	for axis := len(dims) - 1; axis >= 0; axis-- {
		if dims[axis] == 0 {
			return errs.ErrOutOfBounds
		}
		coords[axis] = remaining % dims[axis]
		remaining /= dims[axis]
	}
	return nil
}

func scratchCoords(stack []int64, rank int) ([]int64, []int64) {
	if rank <= len(stack) {
		return stack[:rank], nil
	}
	heap := make([]int64, rank)
	return heap, heap
}

func putScratchCoords([]int64) {}

func byteOffset(base, element, width int64) (int64, error) {
	if base < 0 || element < 0 || width <= 0 || element > (math.MaxInt64-base)/width {
		return 0, errs.ErrShapeOverflow
	}
	delta := element * width
	if base > math.MaxInt64-delta {
		return 0, errs.ErrShapeOverflow
	}
	return base + delta, nil
}

func (b *ReferenceCPUBackend) parallelFor(ctx context.Context, total int64, fn func(int64, int64) error) error {
	if total <= 0 {
		return nil
	}
	workers := b.workers
	if workers < 1 {
		workers = 1
	}
	procs := runtime.GOMAXPROCS(0)
	if workers > procs {
		workers = procs
	}
	if workers == 1 || total == 1 {
		return fn(0, total)
	}
	if int64(workers) > total {
		workers = int(total)
	}
	chunk := (total + int64(workers) - 1) / int64(workers)
	if chunk < 1 {
		chunk = 1
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	setErr := func(err error) {
		if err == nil {
			return
		}
		mu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		mu.Unlock()
	}
	for start := int64(0); start < total; start += chunk {
		end := start + chunk
		if end > total {
			end = total
		}
		if err := ctx.Err(); err != nil {
			setErr(err)
			break
		}
		s, e := start, end
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := ctx.Err(); err != nil {
				setErr(err)
				return
			}
			setErr(fn(s, e))
		}()
	}
	wg.Wait()
	return firstErr
}
