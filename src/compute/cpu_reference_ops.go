package compute

import (
	"context"
	"fmt"
	"math"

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
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased elementwise output is not supported on the generic path; use a separate output storage", errs.ErrInvalidArgument)
	}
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
		// Jalur view bertipe (T44.2): akumulasi langsung di atas span storage
		// pinjaman untuk float32/float64 contiguous, mengeliminasi alokasi
		// []float64 seukuran input dan loop decode terpisahnya. Nilai per
		// elemen dan urutan akumulasi sekuensial row-major identik dengan
		// jalur terstage di bawah (konversi float32->float64 eksak), sehingga
		// hasil bit-sama. View hanya dibaca selama panggilan ini;
		// penulisan output terjadi setelah akumulasi selesai. Kegagalan view
		// (tak sejajar/bukan DirectAccess/big-endian) jatuh ke jalur lama.
		if typedTotal, handled, err := accumulateReductionTyped(ctx, spec, call.Inputs[0], n); handled {
			if err != nil {
				return err
			}
			if spec.Operation == OpMean {
				if n == 0 {
					return fmt.Errorf("%w: mean of empty tensor", errs.ErrInvalidArgument)
				}
				typedTotal /= float64(n)
			}
			return writeFloat(out, 0, spec.DType, typedTotal)
		}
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
	if outNumel > stagedMaxElements {
		return fmt.Errorf("%w: reduction output %d elements exceeds staged limit %d", errs.ErrResourceExhausted, outNumel, stagedMaxElements)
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
//
// Jalur terstage: bila ukuran batch satu matriks muat di batas staged, A dan
// B per batch dibaca sekali ke buffer kontigu (sebelumnya B dibaca ulang untuk
// setiap baris x k) lalu loop blok yang sama dipakai. Aritmetika dan urutan
// akumulasi tidak berubah, jadi hasilnya bit-identik dengan jalur generik.
func (b *ReferenceCPUBackend) executeBatchedMatMul(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased batched matmul output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	aDims := call.Inputs[0].Metadata.Shape().Dims()
	bDims := call.Inputs[1].Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	rows := aDims[len(aDims)-2]
	cols := bDims[len(bDims)-1]
	inner := aDims[len(aDims)-1]
	if rows <= 0 || cols <= 0 || inner <= 0 {
		return b.executeBatchedMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	if rows > math.MaxInt64/inner || inner > math.MaxInt64/cols {
		return b.executeBatchedMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	stagedElems := rows*inner + inner*cols
	if stagedElems > stagedMaxElements {
		return b.executeBatchedMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	aStrides := call.Inputs[0].Metadata.Strides()
	bStrides := call.Inputs[1].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	width := dtBytes(spec.DType)
	batchDims := outDims[:len(outDims)-2]
	batchCount := int64(1)
	for _, d := range batchDims {
		batchCount *= d
	}
	// Span storage diambil sekali per operand (bila tersedia); loop kemudian
	// mengindeks offset relatif tanpa antarmuka per elemen. Bila storage tidak
	// mendukung akses langsung, jalur ReadAt/WriteAt per elemen tetap dipakai.
	aSpanLen, err := call.Inputs[0].Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	bSpanLen, err := call.Inputs[1].Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	outSpanLen, err := out.Metadata.RequiredBytes()
	if err != nil {
		return err
	}
	aSpan, aDirect := directSpan(call.Inputs[0], aSpanLen)
	bSpan, bDirect := directSpan(call.Inputs[1], bSpanLen)
	outSpan, outDirect := directSpan(out, outSpanLen)
	return b.parallelFor(ctx, batchCount, func(start, end int64) error {
		aRaw := make([]byte, width)
		bRaw := make([]byte, width)
		outRaw := make([]byte, width)
		aCoords := make([]int64, len(aDims))
		bCoords := make([]int64, len(bDims))
		outCoords := make([]int64, len(outDims))
		aStage := make([]float64, rows*inner)
		bStage := make([]float64, inner*cols)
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
			// Stage A [rows,inner] dan B [inner,cols] sekali per batch.
			for row := int64(0); row < rows; row++ {
				aCoords[len(aCoords)-2] = row
				for kk := int64(0); kk < inner; kk++ {
					aCoords[len(aCoords)-1] = kk
					off := elementOffset(aStrides, aCoords) * int64(width)
					if aDirect {
						v, err := decodeFloat(spec.DType, aSpan[off:off+int64(width)])
						if err != nil {
							return err
						}
						aStage[row*inner+kk] = v
						continue
					}
					v, err := readFloatAt(call.Inputs[0], aStrides, aCoords, spec.DType, aRaw)
					if err != nil {
						return err
					}
					aStage[row*inner+kk] = v
				}
			}
			for kk := int64(0); kk < inner; kk++ {
				bCoords[len(bCoords)-2] = kk
				for col := int64(0); col < cols; col++ {
					bCoords[len(bCoords)-1] = col
					off := elementOffset(bStrides, bCoords) * int64(width)
					if bDirect {
						v, err := decodeFloat(spec.DType, bSpan[off:off+int64(width)])
						if err != nil {
							return err
						}
						bStage[kk*cols+col] = v
						continue
					}
					v, err := readFloatAt(call.Inputs[1], bStrides, bCoords, spec.DType, bRaw)
					if err != nil {
						return err
					}
					bStage[kk*cols+col] = v
				}
			}
			for row := int64(0); row < rows; row++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				for i := range acc {
					acc[i] = 0
				}
				aRow := aStage[row*inner : (row+1)*inner]
				for kk := int64(0); kk < inner; kk++ {
					x := aRow[kk]
					bRow := bStage[kk*cols : (kk+1)*cols]
					for col := int64(0); col < cols; col++ {
						acc[col] += x * bRow[col]
					}
				}
				outCoords[len(outCoords)-2] = row
				for col := int64(0); col < cols; col++ {
					outCoords[len(outCoords)-1] = col
					value := acc[col]
					if applyRelu {
						value = reluFloat64(value)
					}
					if outDirect {
						off := elementOffset(outStrides, outCoords) * int64(width)
						encodeFloat(spec.DType, value, outSpan[off:off+int64(width)])
						continue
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

// executeBatchedMatMulGeneric adalah jalur lama per elemen; dipakai sebagai
// fallback bila staging melebihi batas memori.
func (b *ReferenceCPUBackend) executeBatchedMatMulGeneric(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	// Penjaga aliasing seperti jalur generik rank-2: penulisan per-baris
	// menyelang dengan pembacaan baris/batch berikutnya, sehingga output
	// yang berbagi storage dengan input akan menimpa input yang belum
	// dibaca (hasil salah senyap + race antar worker paralel).
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased batched matmul output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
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
	if cols > stagedMaxElements {
		return fmt.Errorf("%w: batched matmul output columns %d exceeds staged limit %d", errs.ErrResourceExhausted, cols, stagedMaxElements)
	}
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
