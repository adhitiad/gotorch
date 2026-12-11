package compute

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// PackedGGMLType mengidentifikasi tipe block GGML yang dapat dikonsumsi
// kernel packed. Nilai numeriknya mengikuti spesifikasi GGUF/interop GGML
// persis (F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9,
// Q6_K=14 sejak TASK_36 T36.2); tipe K lain tidak ada di sini dan
// ditolak sebagai unsupported.
type PackedGGMLType uint32

const (
	PackedGGMLF32  PackedGGMLType = 0
	PackedGGMLF16  PackedGGMLType = 1
	PackedGGMLQ4_0 PackedGGMLType = 2
	PackedGGMLQ4_1 PackedGGMLType = 3
	PackedGGMLQ5_0 PackedGGMLType = 6
	PackedGGMLQ5_1 PackedGGMLType = 7
	PackedGGMLQ8_0 PackedGGMLType = 8
	PackedGGMLQ8_1 PackedGGMLType = 9
	PackedGGMLQ6_K PackedGGMLType = 14
)

type packedTypeInfo struct {
	name       string
	blockElems int64
	blockBytes int64
}

// packedTypeInfos adalah tabel subset yang dapat didekode. Urutan dan nilai
// SCALE/packing mengikuti dekoder referensi interop persis; equivalensinya
// dijaga test diferensial di paket inference.
var packedTypeInfos = map[PackedGGMLType]packedTypeInfo{
	PackedGGMLF32:  {name: "F32", blockElems: 1, blockBytes: 4},
	PackedGGMLF16:  {name: "F16", blockElems: 1, blockBytes: 2},
	PackedGGMLQ4_0: {name: "Q4_0", blockElems: 32, blockBytes: 18},
	PackedGGMLQ4_1: {name: "Q4_1", blockElems: 32, blockBytes: 20},
	PackedGGMLQ5_0: {name: "Q5_0", blockElems: 32, blockBytes: 22},
	PackedGGMLQ5_1: {name: "Q5_1", blockElems: 32, blockBytes: 24},
	PackedGGMLQ8_0: {name: "Q8_0", blockElems: 32, blockBytes: 34},
	PackedGGMLQ8_1: {name: "Q8_1", blockElems: 32, blockBytes: 36},
	PackedGGMLQ6_K: {name: "Q6_K", blockElems: 256, blockBytes: 210},
}

// String mengembalikan nama kanonik tipe packed untuk diagnostik.
func (t PackedGGMLType) String() string {
	if info, ok := packedTypeInfos[t]; ok {
		return info.name
	}
	return fmt.Sprintf("packed_ggml_type(%d)", uint32(t))
}

func packedInfoFor(typ PackedGGMLType) (packedTypeInfo, error) {
	info, ok := packedTypeInfos[typ]
	if !ok {
		return packedTypeInfo{}, fmt.Errorf("%w: packed GGML type %d is not in the supported subset", errs.ErrUnsupportedOperation, uint32(typ))
	}
	return info, nil
}

// PackedRowBytes menghitung byte packed untuk satu baris sebanyak elements,
// dengan pemeriksaan kelipatan blok dan overflow.
func PackedRowBytes(typ PackedGGMLType, elements int64) (int64, error) {
	info, err := packedInfoFor(typ)
	if err != nil {
		return 0, err
	}
	if elements < 0 {
		return 0, fmt.Errorf("%w: packed element count %d is negative", errs.ErrInvalidArgument, elements)
	}
	if elements%info.blockElems != 0 {
		return 0, fmt.Errorf("%w: packed type %s element count %d is not a multiple of block size %d", errs.ErrInvalidArgument, typ, elements, info.blockElems)
	}
	blocks := elements / info.blockElems
	if blocks > math.MaxInt64/info.blockBytes {
		return 0, fmt.Errorf("%w: packed byte size overflows", errs.ErrShapeOverflow)
	}
	return blocks * info.blockBytes, nil
}

// PackedDot menghitung hasil kali titik satu baris packed dengan input
// float32. Setiap blok didekode ke buffer kecil sementara lalu diakumulasi
// berurutan dalam float64 (deterministik, sama dengan referensi interop).
func PackedDot(input []float32, typ PackedGGMLType, packedRow []byte) (float64, error) {
	info, err := packedInfoFor(typ)
	if err != nil {
		return 0, err
	}
	wantBytes, err := PackedRowBytes(typ, int64(len(input)))
	if err != nil {
		return 0, err
	}
	if int64(len(packedRow)) != wantBytes {
		return 0, fmt.Errorf("%w: packed row is %d bytes, want %d", errs.ErrInvalidArgument, len(packedRow), wantBytes)
	}
	var total float64
	// Buffer satu blok terbesar (Q6_K 256); tipe blok-32 hanya memakai
	// irisan depannya sehingga semantik/akumulasi tipe lama tidak berubah.
	var blockValues [256]float32
	for start := int64(0); start < int64(len(input)); start += info.blockElems {
		blockStart := start / info.blockElems * info.blockBytes
		segment := blockValues[:info.blockElems]
		if err := decodePackedBlock(typ, packedRow[blockStart:blockStart+info.blockBytes], segment); err != nil {
			return 0, err
		}
		for i, value := range segment {
			total += float64(input[start+int64(i)]) * float64(value)
		}
	}
	return total, nil
}

// DecodePackedRow mendekode satu baris packed menjadi nilai float32
// urutan elemen logis. Panjang baris harus persis PackedRowBytes(typ, inDim).
func DecodePackedRow(typ PackedGGMLType, packedRow []byte, inDim int) ([]float32, error) {
	info, err := packedInfoFor(typ)
	if err != nil {
		return nil, err
	}
	if inDim <= 0 {
		return nil, fmt.Errorf("%w: packed row inDim must be positive", errs.ErrInvalidArgument)
	}
	wantBytes, err := PackedRowBytes(typ, int64(inDim))
	if err != nil {
		return nil, err
	}
	if int64(len(packedRow)) != wantBytes {
		return nil, fmt.Errorf("%w: packed row is %d bytes, want %d", errs.ErrInvalidArgument, len(packedRow), wantBytes)
	}
	out := make([]float32, inDim)
	for start := int64(0); start < int64(inDim); start += info.blockElems {
		blockStart := start / info.blockElems * info.blockBytes
		if err := decodePackedBlock(typ, packedRow[blockStart:blockStart+info.blockBytes], out[start:start+info.blockElems]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// PackedMatVec menghitung input @ W^T di mana W adalah packed rows sebanyak
// outDim, masing-masing inDim elemen dalam format packed yang sama. Panjang
// packed harus persis PackedRowBytes(typ,inDim)*outDim.
// parallelWorkers mengembalikan jumlah goroutine worker untuk pekerjaan
// paralel atas total elemen, dengan menyisakan thread untuk sistem dan
// aplikasi lain (browser/IDE): cadangan 2–4 thread (sekitar seperempat
// GOMAXPROCS, minimal setara 1 core pada SMT), dibatasi total elemen.
func parallelWorkers(total int64) int {
	procs := runtime.GOMAXPROCS(0)
	reserve := procs / 4
	if reserve < 2 {
		reserve = 2
	}
	if reserve > 4 {
		reserve = 4
	}
	if procs <= 2 {
		reserve = 1
	}
	workers := procs - reserve
	if workers < 1 {
		workers = 1
	}
	if int64(workers) > total {
		workers = int(total)
	}
	return workers
}

func PackedMatVec(input []float32, packed []byte, typ PackedGGMLType, inDim, outDim int) ([]float32, error) {
	if inDim <= 0 || outDim <= 0 {
		return nil, fmt.Errorf("%w: packed matvec dims must be positive", errs.ErrInvalidArgument)
	}
	if len(input) != inDim {
		return nil, fmt.Errorf("%w: packed matvec input %d values, want %d", errs.ErrInvalidArgument, len(input), inDim)
	}
	rowBytes, err := PackedRowBytes(typ, int64(inDim))
	if err != nil {
		return nil, err
	}
	if rowBytes > math.MaxInt64/int64(outDim) {
		return nil, fmt.Errorf("%w: packed matvec byte size overflows", errs.ErrShapeOverflow)
	}
	if int64(len(packed)) != rowBytes*int64(outDim) {
		return nil, fmt.Errorf("%w: packed matvec is %d bytes, want %d", errs.ErrInvalidArgument, len(packed), rowBytes*int64(outDim))
	}
	out := make([]float32, outDim)
	rb := int(rowBytes)
	// Paralel atas baris output untuk pekerjaan besar: tiap baris adalah
	// dot product independen dengan urutan akumulasi internal yang sama
	// seperti jalur sekuensial, sehingga hasil bit-identik.
	if int64(inDim)*int64(outDim) >= 1<<18 && outDim > 1 {
		workers := parallelWorkers(int64(outDim))
		if workers > 1 {
			chunk := (outDim + workers - 1) / workers
			var wg sync.WaitGroup
			var mu sync.Mutex
			var firstErr error
			for start := 0; start < outDim; start += chunk {
				end := start + chunk
				if end > outDim {
					end = outDim
				}
				wg.Add(1)
				go func(start, end int) {
					defer wg.Done()
					for row := start; row < end; row++ {
						dot, err := PackedDot(input, typ, packed[row*rb:(row+1)*rb])
						if err != nil {
							mu.Lock()
							if firstErr == nil {
								firstErr = err
							}
							mu.Unlock()
							return
						}
						out[row] = float32(dot)
					}
				}(start, end)
			}
			wg.Wait()
			if firstErr != nil {
				return nil, firstErr
			}
			return out, nil
		}
	}
	for row := 0; row < outDim; row++ {
		dot, err := PackedDot(input, typ, packed[row*rb:(row+1)*rb])
		if err != nil {
			return nil, err
		}
		out[row] = float32(dot)
	}
	return out, nil
}

func decodePackedBlock(typ PackedGGMLType, block []byte, out []float32) error {
	info, err := packedInfoFor(typ)
	if err != nil {
		return err
	}
	if int64(len(block)) != info.blockBytes || int64(len(out)) != info.blockElems {
		return fmt.Errorf("%w: packed block for %s has %d bytes and %d outputs", errs.ErrInvalidArgument, typ, len(block), len(out))
	}
	switch typ {
	case PackedGGMLF32:
		out[0] = math.Float32frombits(binary.LittleEndian.Uint32(block))
	case PackedGGMLF16:
		out[0] = packedHalfToFloat32(binary.LittleEndian.Uint16(block))
	case PackedGGMLQ4_0:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		for i := 0; i < 16; i++ {
			b := block[2+i]
			out[i] = scale * float32(int(b&0x0f)-8)
			out[i+16] = scale * float32(int(b>>4)-8)
		}
	case PackedGGMLQ4_1:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := packedHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
		for i := 0; i < 16; i++ {
			b := block[4+i]
			out[i] = scale*float32(b&0x0f) + minimum
			out[i+16] = scale*float32(b>>4) + minimum
		}
	case PackedGGMLQ5_0:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		highBits := binary.LittleEndian.Uint32(block[2:6])
		for i := 0; i < 16; i++ {
			b := block[6+i]
			low := int32(b & 0x0f)
			if (highBits>>uint(i))&1 != 0 {
				low += 16
			}
			high := int32(b >> 4)
			if (highBits>>uint(i+16))&1 != 0 {
				high += 16
			}
			out[i] = scale * float32(low-16)
			out[i+16] = scale * float32(high-16)
		}
	case PackedGGMLQ5_1:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := packedHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
		highBits := binary.LittleEndian.Uint32(block[4:8])
		for i := 0; i < 16; i++ {
			b := block[8+i]
			low := int32(b & 0x0f)
			if (highBits>>uint(i))&1 != 0 {
				low += 16
			}
			high := int32(b >> 4)
			if (highBits>>uint(i+16))&1 != 0 {
				high += 16
			}
			out[i] = scale*float32(low) + minimum
			out[i+16] = scale*float32(high) + minimum
		}
	case PackedGGMLQ8_0:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		for i := 0; i < 32; i++ {
			out[i] = scale * float32(int8(block[2+i]))
		}
	case PackedGGMLQ8_1:
		scale := packedHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := packedHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
		for i := 0; i < 32; i++ {
			out[i] = scale*float32(int8(block[4+i])) + minimum
		}
	case PackedGGMLQ6_K:
		return decodePackedQ6KBlock(block, out)
	}
	return nil
}

func packedHalfToFloat32(h uint16) float32 {
	sign := (h >> 15) & 1
	exp := (h >> 10) & 0x1f
	frac := h & 0x3ff
	applySign := func(v float64) float32 {
		f := float32(v)
		if sign != 0 {
			return -f
		}
		return f
	}
	switch {
	case exp == 0:
		if frac == 0 {
			if sign != 0 {
				return float32(math.Copysign(0, -1))
			}
			return 0
		}
		return applySign(math.Ldexp(float64(frac), -24))
	case exp == 31:
		if frac == 0 {
			return applySign(math.Inf(1))
		}
		return float32(math.NaN())
	default:
		return applySign(math.Ldexp(1+float64(frac)/1024, int(exp)-15))
	}
}
