package compute

import (
	"context"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// stagedMaxElements membatasi jalur contiguous terstage: di atas ambang ini
// kernel memakai jalur generik streaming agar tidak mengalokasikan salinan
// seukuran tensor penuh.
const stagedMaxElements = 1 << 26

// matMulRowBlock adalah jumlah baris yang diakumulasi bersama dalam satu
// blok: panel B dibaca dari cache untuk seluruh blok sebelum baris berikut.
const matMulRowBlock = 32

func readStageFloats(arg Argument, dt dtype.DType) ([]float64, bool) {
	count, err := arg.Metadata.Numel()
	if err != nil || count > stagedMaxElements {
		return nil, false
	}
	width := dtBytes(dt)
	if count == 0 {
		return []float64{}, true
	}
	// Fast-path langsung: decode dari slice pinjaman storage tanpa copy
	// staging []byte terlebih dulu. Hasil decode identik karena
	// decodeFloat yang sama; kegagalan jalur langsung jatuh ke salinan.
	raw, direct := directSpan(arg, count*int64(width))
	if !direct {
		raw = make([]byte, int(count)*width)
		n, err := arg.Storage.ReadAt(raw, arg.Offset)
		if err != nil || int64(n) != int64(len(raw)) {
			return nil, false
		}
	}
	vals := make([]float64, count)
	for i := int64(0); i < count; i++ {
		v, err := decodeFloat(dt, raw[i*int64(width):(i+1)*int64(width)])
		if err != nil {
			return nil, false
		}
		vals[i] = v
	}
	return vals, true
}

// accumulateReductionTyped mengakumulasi nilai float32/float64 contiguous
// langsung dari view bertipe atas storage pinjaman (T44.2). Urutan dan
// aritmetika per elemen identik dengan loop terstage readStageFloats:
// total float64 sekuensial row-major dengan konversi float32->float64 yang
// eksak, sehingga hasil bit-sama. handled=false berarti pemanggil wajib
// memakai jalur staging lama (dtype lain, atau view tidak tersedia).
func accumulateReductionTyped(ctx context.Context, spec KernelSpec, in Argument, n int64) (float64, bool, error) {
	// Ambang ukuran yang sama dengan jalur typed elementwise (T44.2):
	// di bawah 1024 elemen jalur staging lama sudah murah dan overhead
	// tetap view tidak menguntungkan.
	if n < 1024 {
		return 0, false, nil
	}
	switch spec.DType {
	case dtype.Float32:
		view, ok := float32DirectView(in, n)
		if !ok {
			return 0, false, nil
		}
		total := float64(0)
		for i, v := range view {
			if i&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return 0, true, err
				}
			}
			total += float64(v)
		}
		return total, true, nil
	case dtype.Float64:
		view, ok := float64DirectView(in, n)
		if !ok {
			return 0, false, nil
		}
		total := float64(0)
		for i, v := range view {
			if i&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return 0, true, err
				}
			}
			total += v
		}
		return total, true, nil
	default:
		return 0, false, nil
	}
}

// readStageRaw membaca storage contiguous apa adanya tanpa materialisasi
// []float64 tambahan (T28.3): kernel mendecode per elemen langsung dari
// byte mentah, sehingga hanya satu alokasi per operand. Nilai yang
// dihasilkan identik dengan readStageFloats karena decodeFloat yang sama.
//
// Bila storage mendukung DirectAccess, slice yang dikembalikan adalah
// pinjaman atas storage itu sendiri (tanpa copy) dan hanya boleh dipakai
// selama pemanggilan Execute yang sedang berjalan, sebelum penulisan
// output apa pun ke storage yang mungkin beralias — semua pemakai saat
// ini memenuhi syarat itu (jalur elementwise contiguous membaca tuntas
// sebelum WriteAt output, kecuali penjaga aliasing menulis langsung).
func readStageRaw(arg Argument, dt dtype.DType) ([]byte, bool) {
	count, err := arg.Metadata.Numel()
	if err != nil || count > stagedMaxElements {
		return nil, false
	}
	width := dtBytes(dt)
	if count == 0 {
		return []byte{}, true
	}
	if raw, direct := directSpan(arg, count*int64(width)); direct {
		return raw, true
	}
	raw := make([]byte, int(count)*width)
	n, err := arg.Storage.ReadAt(raw, arg.Offset)
	if err != nil || int64(n) != int64(len(raw)) {
		return nil, false
	}
	return raw, true
}

func writeStageFloats(arg Argument, dt dtype.DType, vals []float64) error {
	width := dtBytes(dt)
	// Fast-path langsung: encode langsung ke slice pinjaman storage output
	// tanpa buffer mentah perantara. Pemakai helper ini selalu menulis
	// setelah seluruh pembacaan input selesai (matmul/conv terstage).
	if len(vals) > 0 {
		if span, direct := directSpan(arg, int64(len(vals))*int64(width)); direct {
			for i, v := range vals {
				encodeFloat(dt, v, span[i*width:(i+1)*width])
			}
			return nil
		}
	}
	raw := make([]byte, len(vals)*width)
	for i, v := range vals {
		encodeFloat(dt, v, raw[i*width:(i+1)*width])
	}
	if len(raw) == 0 {
		return nil
	}
	n, err := arg.Storage.WriteAt(raw, arg.Offset)
	if err != nil {
		return err
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

// elementwiseFloat adalah semantik per-elemen bersama untuk jalur generik
// dan jalur contiguous terstage (binary=true memakai z, selain itu unary).
func elementwiseFloat(op string, x, z float64, binary bool) float64 {
	if binary {
		switch op {
		case OpAdd:
			return x + z
		case OpSub:
			return x - z
		case OpMul:
			return x * z
		case OpDiv:
			return x / z
		case OpGt:
			if x > z {
				return 1
			}
			return 0
		case OpLt:
			if x < z {
				return 1
			}
			return 0
		case OpEq:
			if x == z {
				return 1
			}
			return 0
		case OpMax:
			return math.Max(x, z)
		case OpMin:
			return math.Min(x, z)
		}
		return 0
	}
	switch op {
	case OpNeg:
		return -x
	case OpExp:
		return math.Exp(x)
	case OpLog:
		return math.Log(x)
	case OpReLU:
		return reluFloat64(x)
	case OpAbs:
		return math.Abs(x)
	case OpSqrt:
		return math.Sqrt(x)
	case OpSigmoid:
		return 1 / (1 + math.Exp(-x))
	case OpTanh:
		return math.Tanh(x)
	}
	return 0
}

// elementwiseFloat32 adalah semantik per-elemen dalam float32 native
// untuk add/sub/mul. Komputasi langsung dalam float32 (tidak melalui
// promosi float64) sehingga tidak ada double-rounding. Hasil bit-sama
// dengan jalur float64-promosi untuk add/sub/mul karena operan float32
// (mantisa 24 bit) dalam float64 (mantisa 53 bit) dapat direpresentasikan
// eksak sebelum pembulatan akhir ke float32. Div sengaja tidak termasuk:
// hasil bagi float32 dalam float64 belum tentu eksak, sehingga
// pembulatan dua kali (float64 -> float32) mungkin tidak bit-sama dengan
// pembagian float32 langsung.
func elementwiseFloat32(op string, x, z float32, binary bool) float32 {
	if !binary {
		return 0
	}
	switch op {
	case OpAdd:
		return x + z
	case OpSub:
		return x - z
	case OpMul:
		return x * z
	}
	return 0
}

func broadcastContiguousIndex(outCoords, inDims []int64) int64 {
	offset := len(outCoords) - len(inDims)
	idx := int64(0)
	stride := int64(1)
	for pos := len(inDims) - 1; pos >= 0; pos-- {
		if inDims[pos] != 1 {
			idx += outCoords[offset+pos] * stride
		}
		stride *= inDims[pos]
	}
	return idx
}

func (b *ReferenceCPUBackend) executeElementwiseContiguous(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	// Jalur mentah (T28.3): decode per elemen langsung dari byte storage
	// contiguous dan encode langsung ke buffer output mentah, tanpa
	// materialisasi slice []float64 per operand. Aritmetika per elemen dan
	// decode/encode-nya identik dengan jalur terstage lama, sehingga hasil
	// bit-sama; kegagalan staging tetap jatuh ke jalur generik.
	// Buffer output mentah berukuran count elemen; batasi agregatnya pada
	// ambang staging yang sama agar broadcast dari operand kecil ke output
	// raksasa tidak mengalokasikan buffer raksasa sebelum fallback. Operand
	// tetap dibatasi readStageRaw per-operand, dan jalur generik streaming
	// menangani kasus di luar ambang tanpa materialisasi penuh.
	if count < 0 || count > stagedMaxElements {
		return b.executeElementwiseGeneric(ctx, spec, call, out, count)
	}
	width := dtBytes(spec.DType)
	raws := make([][]byte, len(call.Inputs))
	for i, in := range call.Inputs {
		raw, ok := readStageRaw(in, spec.DType)
		if !ok {
			return b.executeElementwiseGeneric(ctx, spec, call, out, count)
		}
		raws[i] = raw
	}
	outDims := out.Metadata.Shape().Dims()
	inputDims := make([][]int64, len(call.Inputs))
	for i, in := range call.Inputs {
		inputDims[i] = in.Metadata.Shape().Dims()
	}
	// Penulisan langsung ke storage output bila didukung dan tidak
	// beralias dengan input mana pun; selain itu buffer mentah + WriteAt
	// seperti jalur lama (semantik alias in-place tetap dipertahankan).
	// Penjaga terdiri dari dua lapis: identitas handle storage, dan —
	// otoritatif — tumpang tindih span memori dengan input pinjaman mana
	// pun (handle retain-saudara atas alokasi yang sama lolos lapis
	// pertama tetapi tertangkap di sini).
	outRaw, directOut := directSpan(out, count*int64(width))
	if directOut && aliasesAnyInput(out, call) {
		directOut = false
		outRaw = nil
	}
	if directOut {
		for i, in := range call.Inputs {
			if borrowedSpanOverlaps(in, int64(len(raws[i])), outRaw) {
				directOut = false
				outRaw = nil
				break
			}
		}
	}
	// Jalur typed same-shape (T44.2): hanya bila output langsung dan
	// terbukti tidak beralias dengan input pinjaman (penjaga di atas), dan
	// di atas ambang ukuran 1024 elemen (di bawahnya overhead tetap view
	// melebihi penghematan; terukur add n=256 melambat tanpa gerbang ini).
	if directOut && count >= 1024 && sameShapeContiguousInputs(call.Inputs, outDims, inputDims) {
		if handled, err := b.executeElementwiseSameShapeTyped(ctx, spec, call.Inputs, out, count); handled {
			return err
		}
	}
	if !directOut {
		outRaw = make([]byte, int(count)*width)
	}
	isBinary := len(call.Inputs) == 2
	err := b.parallelFor(ctx, count, func(start, end int64) error {
		var coordsStack [8]int64
		coords, heap := scratchCoords(coordsStack[:], len(outDims))
		if heap != nil {
			defer putScratchCoords(heap)
		}
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(outDims, i, coords); err != nil {
				return err
			}
			xIndex := broadcastContiguousIndex(coords, inputDims[0])
			x, err := decodeFloat(spec.DType, raws[0][xIndex*int64(width):(xIndex+1)*int64(width)])
			if err != nil {
				return err
			}
			var z float64
			if isBinary {
				zIndex := broadcastContiguousIndex(coords, inputDims[1])
				z, err = decodeFloat(spec.DType, raws[1][zIndex*int64(width):(zIndex+1)*int64(width)])
				if err != nil {
					return err
				}
			}
			encodeFloat(spec.DType, elementwiseFloat(spec.Operation, x, z, isBinary), outRaw[i*int64(width):(i+1)*int64(width)])
		}
		return nil
	})
	if err != nil {
		return err
	}
	if directOut || len(outRaw) == 0 {
		return nil
	}
	n, err := out.Storage.WriteAt(outRaw, out.Offset)
	if err != nil {
		return err
	}
	if n != len(outRaw) {
		return errs.ErrInvalidState
	}
	return nil
}

func matMulAllContiguous(call Invocation, out Argument) bool {
	if out.Metadata.Layout() != tensor.LayoutContiguous {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous {
			return false
		}
	}
	return true
}

func (b *ReferenceCPUBackend) executeMatMulContiguous(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) error {
	// Jalur typed float32/float64 (TASK_48 T48.2): menghindari staging []float64
	// penuh untuk input/output saat view contiguous tersedia. Fallback ke jalur
	// staging lama untuk dtype/ukuran/view yang tidak memenuhi syarat.
	if handled, err := b.executeMatMulContiguousTyped(ctx, spec, call, out, applyRelu); handled {
		return err
	}
	aDims := call.Inputs[0].Metadata.Shape().Dims()
	bDims := call.Inputs[1].Metadata.Shape().Dims()
	m, k, n := aDims[0], aDims[1], bDims[1]
	aVals, ok := readStageFloats(call.Inputs[0], spec.DType)
	if !ok {
		return b.executeMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	bVals, ok := readStageFloats(call.Inputs[1], spec.DType)
	if !ok {
		return b.executeMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	// Keluaran staged dibatasi ambang yang sama dengan input: di atasnya
	// jalur generik streaming menangani tanpa materialisasi penuh, dan
	// produk m*n tidak pernah dialokasikan sebelum batas terperiksa.
	if m < 0 || n < 0 || (m > 0 && n > stagedMaxElements/m) {
		return b.executeMatMulGeneric(ctx, spec, call, out, applyRelu)
	}
	outCount := m * n
	outVals := make([]float64, outCount)
	err := b.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
		acc := make([]float64, matMulRowBlock*int(n))
		for blockStart := rowStart; blockStart < rowEnd; blockStart += matMulRowBlock {
			blockRows := rowEnd - blockStart
			if blockRows > matMulRowBlock {
				blockRows = matMulRowBlock
			}
			blockAcc := acc[:blockRows*n]
			for i := range blockAcc {
				blockAcc[i] = 0
			}
			for kk := int64(0); kk < k; kk++ {
				if kk&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				bRow := bVals[kk*n : kk*n+n]
				for r := int64(0); r < blockRows; r++ {
					x := aVals[(blockStart+r)*k+kk]
					rowAcc := blockAcc[r*n : r*n+n]
					for col := int64(0); col < n; col++ {
						rowAcc[col] += x * bRow[col]
					}
				}
			}
			for r := int64(0); r < blockRows; r++ {
				copy(outVals[(blockStart+r)*n:(blockStart+r)*n+n], blockAcc[r*n:r*n+n])
				if applyRelu {
					for col := int64(0); col < n; col++ {
						idx := (blockStart+r)*n + col
						outVals[idx] = reluFloat64(outVals[idx])
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	return writeStageFloats(out, spec.DType, outVals)
}
