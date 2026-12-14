package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
// Matmul dengan B tertranspos-contiguous (pola bobot Linear [out, in])
// dicoba lebih dulu pada kernel typed T48.4 agar tidak distage penuh.
func (b *ReferenceCPUBackend) executeMatMulImpl(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	if handled, err := b.executeMatMulTransposedBTyped(ctx, spec, call, out, applyRelu); handled {
		return err
	}
	if matMulAllContiguous(call, out) {
		return b.executeMatMulContiguous(ctx, spec, call, out, applyRelu)
	}
	return b.executeMatMulGeneric(ctx, spec, call, out, applyRelu)
}

func (b *ReferenceCPUBackend) executeMatMulGeneric(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased matmul output is not supported on the generic path; use a separate output storage", errs.ErrInvalidArgument)
	}
	aDims, bDims := call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims()
	aStrides := call.Inputs[0].Metadata.Strides()
	bStrides := call.Inputs[1].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	width := dtBytes(spec.DType)
	nCols := bDims[1]
	nK := aDims[1]
	// Bentuk tiga input membawa bias rank-1 [nCols] yang ditambah
	// dalam float64 sebelum relu/pembulatan (T48.4 bias epilogue);
	// nilai bias dimuat sekali di sini agar tidak dibaca ulang per
	// baris dan tidak pernah dibuang oleh jalur fallback mana pun.
	var biasVals []float64
	if len(call.Inputs) == 3 {
		biasArg := call.Inputs[2]
		biasStrides := biasArg.Metadata.Strides()
		biasRaw := make([]byte, width)
		biasVals = make([]float64, nCols)
		for col := int64(0); col < nCols; col++ {
			value, err := readFloatAt(biasArg, biasStrides, []int64{col}, spec.DType, biasRaw)
			if err != nil {
				return err
			}
			biasVals[col] = value
		}
	}
	return b.parallelFor(ctx, aDims[0], func(rowStart, rowEnd int64) error {
		var aRawBuf, bRawBuf, outRawBuf [8]byte
		aRaw := aRawBuf[:width]
		bRaw := bRawBuf[:width]
		outRaw := outRawBuf[:width]
		aCoords := [2]int64{}
		bCoords := [2]int64{}
		outCoords := [2]int64{}
		// Akumulator dibatasi per blok kolom: jalur generik adalah tujuan
		// fallback untuk keluaran raksasa (termasuk k=0 dengan n bebas),
		// jadi akumulator nCols penuh per worker tidak boleh dialokasikan.
		blockCols := nCols
		const genericMatMulColBlock = int64(1 << 20)
		if blockCols > genericMatMulColBlock {
			blockCols = genericMatMulColBlock
		}
		acc := make([]float64, blockCols)
		for row := rowStart; row < rowEnd; row++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			aCoords[0] = row
			for colStart := int64(0); colStart < nCols; colStart += blockCols {
				colEnd := colStart + blockCols
				if colEnd > nCols {
					colEnd = nCols
				}
				for i := range acc[:colEnd-colStart] {
					acc[i] = 0
				}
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
					for col := colStart; col < colEnd; col++ {
						bCoords[1] = col
						y, err := readFloatAt(call.Inputs[1], bStrides, bCoords[:], spec.DType, bRaw)
						if err != nil {
							return err
						}
						acc[col-colStart] += x * y
					}
				}
				outCoords[0] = row
				for col := colStart; col < colEnd; col++ {
					outCoords[1] = col
					value := acc[col-colStart]
					if biasVals != nil {
						value += biasVals[col]
					}
					if applyRelu {
						value = reluFloat64(value)
					}
					encodeFloat(spec.DType, value, outRaw)
					if err := writeFloatAt(out, outStrides, outCoords[:], outRaw); err != nil {
						return err
					}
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
	// Fast-path langsung: decode dari slice pinjaman pada offset yang sama;
	// semantik interleaving baca/tulis jalur generik tidak berubah.
	if span, direct := directAt(arg, offset, len(raw)); direct {
		return decodeFloat(dt, span)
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
	if span, direct := directAt(arg, offset, len(raw)); direct {
		return decodeFloat(dt, span)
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
// Konversi FP16/BF16 dilakukan langsung dari float64 (single rounding):
// lewat float32 adalah double rounding yang salah 1 ulp pada kasus
// tepat-di-atas-halfway (klaim kontrak di cpu_reference.go).
func encodeFloat(dt dtype.DType, value float64, raw []byte) {
	switch dt {
	case dtype.Float16:
		binary.LittleEndian.PutUint16(raw, uint16(tensor.Float64ToFloat16Bits(value)))
	case dtype.BFloat16:
		binary.LittleEndian.PutUint16(raw, uint16(tensor.Float64ToBFloat16Bits(value)))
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
	// Fast-path langsung: salin byte terencode ke slice pinjaman pada
	// offset yang sama; interleaving per elemen identik dengan WriteAt.
	if span, direct := directAt(arg, offset, len(raw)); direct {
		copy(span, raw)
		return nil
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
