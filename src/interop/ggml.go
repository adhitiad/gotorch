package interop

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// GGMLType mengidentifikasi tipe tensor GGML/GGUF. Registry ini sengaja
// terpisah dari skema kuantisasi generik paket quantization: layout blok,
// skala, dan packing GGML dipertahankan persis dan tidak pernah ditafsirkan
// ulang sebagai INT4/INT8 generik.
type GGMLType uint32

const (
	GGMLTypeF32  GGMLType = 0
	GGMLTypeF16  GGMLType = 1
	GGMLTypeQ4_0 GGMLType = 2
	GGMLTypeQ4_1 GGMLType = 3
	GGMLTypeQ5_0 GGMLType = 6
	GGMLTypeQ5_1 GGMLType = 7
	GGMLTypeQ8_0 GGMLType = 8
	GGMLTypeQ8_1 GGMLType = 9
	// Tipe K berikut terdaftar untuk perhitungan ukuran byte agar parser
	// GGUF dapat mengenumerasi file nyata. Q6_K dapat didekode sejak
	// TASK_36 T36.1 (decoder referensi di ggml_q6k.go); sisanya tetap
	// ukuran-saja tanpa decoder pada subset ini.
	GGMLTypeQ2_K GGMLType = 10
	GGMLTypeQ3_K GGMLType = 11
	GGMLTypeQ4_K GGMLType = 12
	GGMLTypeQ5_K GGMLType = 13
	GGMLTypeQ6_K GGMLType = 14
	GGMLTypeQ8_K GGMLType = 15
	// BF16 adalah tipe GGML distinct (bukan F16): nilai enum 30 dipin
	// dari enum ggml_type upstream ggml (include/ggml.h, diretrieval
	// 2026-12-12 untuk TASK_39 T39.1). Decode-nya hanya separator
	// penyimpanan: bit digeser 16 menjadi float32; tidak menjadikan
	// BF16 target compute model dan tidak menyerap pekerjaan K-quant
	// TASK_36.
	GGMLTypeBF16 GGMLType = 30
)

type ggmlTypeInfo struct {
	name       string
	blockElems int64
	blockBytes int64
	decodable  bool
}

var ggmlTypeInfos = map[GGMLType]ggmlTypeInfo{
	GGMLTypeF32:  {name: "F32", blockElems: 1, blockBytes: 4, decodable: true},
	GGMLTypeF16:  {name: "F16", blockElems: 1, blockBytes: 2, decodable: true},
	GGMLTypeQ4_0: {name: "Q4_0", blockElems: 32, blockBytes: 18, decodable: true},
	GGMLTypeQ4_1: {name: "Q4_1", blockElems: 32, blockBytes: 20, decodable: true},
	GGMLTypeQ5_0: {name: "Q5_0", blockElems: 32, blockBytes: 22, decodable: true},
	GGMLTypeQ5_1: {name: "Q5_1", blockElems: 32, blockBytes: 24, decodable: true},
	GGMLTypeQ8_0: {name: "Q8_0", blockElems: 32, blockBytes: 34, decodable: true},
	GGMLTypeQ8_1: {name: "Q8_1", blockElems: 32, blockBytes: 36, decodable: true},
	GGMLTypeQ2_K: {name: "Q2_K", blockElems: 256, blockBytes: 84},
	GGMLTypeQ3_K: {name: "Q3_K", blockElems: 256, blockBytes: 110},
	GGMLTypeQ4_K: {name: "Q4_K", blockElems: 256, blockBytes: 144},
	GGMLTypeQ5_K: {name: "Q5_K", blockElems: 256, blockBytes: 176},
	GGMLTypeQ6_K: {name: "Q6_K", blockElems: 256, blockBytes: 210, decodable: true},
	GGMLTypeQ8_K: {name: "Q8_K", blockElems: 256, blockBytes: 292},
	GGMLTypeBF16: {name: "BF16", blockElems: 1, blockBytes: 2, decodable: true},
}

// String mengembalikan nama kanonik tipe GGML.
func (t GGMLType) String() string {
	if info, ok := ggmlTypeInfos[t]; ok {
		return info.name
	}
	return fmt.Sprintf("ggml_type(%d)", uint32(t))
}

// BlockLayout mengembalikan jumlah elemen dan byte per blok tipe ini.
// ok=false berarti tipe di luar registry; entri size-only (K-quants)
// melaporkan layout ukuran mereka tanpa decoder.
func (t GGMLType) BlockLayout() (elements int64, bytes int64, ok bool) {
	info, found := ggmlTypeInfos[t]
	if !found {
		return 0, 0, false
	}
	return info.blockElems, info.blockBytes, true
}

// GGMLTypes mengembalikan daftar tipe subset awal yang terdaftar secara
// terurut berdasarkan nilai enum.
func GGMLTypes() []GGMLType {
	return []GGMLType{
		GGMLTypeF32, GGMLTypeF16, GGMLTypeQ4_0, GGMLTypeQ4_1,
		GGMLTypeQ5_0, GGMLTypeQ5_1, GGMLTypeQ8_0, GGMLTypeQ8_1,
		GGMLTypeQ6_K, GGMLTypeBF16,
	}
}

// ggmlHalfToFloat32 mengonversi satu nilai half IEEE 754 binary16 ke float32.
func ggmlHalfToFloat32(h uint16) float32 {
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

// GGMLTensorBytes menghitung ukuran byte payload untuk elemen dengan tipe
// terdaftar, dengan pemeriksaan overflow dan kelipatan blok.
func GGMLTensorBytes(typ GGMLType, elements int64) (int64, error) {
	info, ok := ggmlTypeInfos[typ]
	if !ok {
		return 0, fmt.Errorf("%w: GGML tensor type %d is not in the supported initial subset", errs.ErrUnsupportedOperation, uint32(typ))
	}
	if elements < 0 {
		return 0, fmt.Errorf("%w: GGML element count %d is negative", errs.ErrInvalidArgument, elements)
	}
	if elements%info.blockElems != 0 {
		return 0, fmt.Errorf("%w: GGML type %s element count %d is not a multiple of block size %d", errs.ErrInvalidArgument, typ, elements, info.blockElems)
	}
	blocks := elements / info.blockElems
	if blocks > math.MaxInt64/info.blockBytes {
		return 0, fmt.Errorf("%w: GGML tensor byte size overflows", errs.ErrShapeOverflow)
	}
	return blocks * info.blockBytes, nil
}

// DequantizeGGMLTensor mendekode satu tensor GGML subset awal menjadi nilai
// float32 dalam urutan logis elemen. Data harus berukuran tepat seperti yang
// dihitung GGMLTensorBytes; fungsi ini adalah referensi Pure Go yang menjadi
// acuan pengujian kernel berpaket lain.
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

func DequantizeGGMLTensor(typ GGMLType, data []byte, elements int64) ([]float32, error) {
	wantBytes, err := GGMLTensorBytes(typ, elements)
	if err != nil {
		return nil, err
	}
	if !ggmlTypeInfos[typ].decodable {
		return nil, fmt.Errorf("%w: GGML type %s is size-registered for parsing but has no decoder in the initial subset", errs.ErrUnsupportedOperation, typ)
	}
	if int64(len(data)) != wantBytes {
		return nil, fmt.Errorf("%w: GGML type %s payload is %d bytes, want %d", errs.ErrInvalidSerialization, typ, len(data), wantBytes)
	}
	info := ggmlTypeInfos[typ]
	out := make([]float32, elements)
	blocks := (elements + info.blockElems - 1) / info.blockElems
	decodeRange := func(blockLo, blockHi int64) error {
		for blockIdx := blockLo; blockIdx < blockHi; blockIdx++ {
			start := blockIdx * info.blockElems
			end := start + info.blockElems
			if end > elements {
				end = elements
			}
			blockStart := blockIdx * info.blockBytes
			block := data[blockStart : blockStart+info.blockBytes]
			if err := decodeGGMLBlock(typ, block, out[start:end]); err != nil {
				return err
			}
		}
		return nil
	}
	// Paralel atas blok untuk tensor besar: tiap blok independen dan
	// menulis segmen out yang disjoin, sehingga hasil identik dengan
	// loop sekuensial. Blok parsial terakhir tetap diteruskan apa adanya
	// (decodeGGMLBlock menolak panjang segmen yang salah seperti semula).
	if blocks >= 64 && elements >= 1<<20 {
		workers := parallelWorkers(blocks)
		if workers > 1 {
			chunk := (blocks + int64(workers) - 1) / int64(workers)
			var wg sync.WaitGroup
			var mu sync.Mutex
			var firstErr error
			for lo := int64(0); lo < blocks; lo += chunk {
				hi := lo + chunk
				if hi > blocks {
					hi = blocks
				}
				wg.Add(1)
				go func(lo, hi int64) {
					defer wg.Done()
					if err := decodeRange(lo, hi); err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						mu.Unlock()
					}
				}(lo, hi)
			}
			wg.Wait()
			if firstErr != nil {
				return nil, firstErr
			}
			return out, nil
		}
	}
	if err := decodeRange(0, blocks); err != nil {
		return nil, err
	}
	return out, nil
}

// DotGGMLTensorFloat32 menghitung hasil kali titik input dengan satu tensor
// GGML berpaket tanpa selalu mematerialisasi seluruh tensor yang didekuantisasi:
// setiap blok didekode ke buffer kecil sementara lalu diakumulasi berurutan.
// Akumulasi dilakukan dalam float64 untuk determinisme referensi.
func DotGGMLTensorFloat32(input []float32, typ GGMLType, packed []byte) (float64, error) {
	return dotGGMLTensorFloat32(nil, input, typ, packed)
}

// DotGGMLTensorFloat32Context sama dengan DotGGMLTensorFloat32 tetapi
// memeriksa ctx pada setiap blok, sehingga pembatalan di tengah tensor
// besar berhenti pada batas blok berikutnya alih-alih berjalan sampai
// selesai. ctx nil ditolak.
func DotGGMLTensorFloat32Context(ctx context.Context, input []float32, typ GGMLType, packed []byte) (float64, error) {
	if ctx == nil {
		return 0, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return dotGGMLTensorFloat32(ctx, input, typ, packed)
}

func dotGGMLTensorFloat32(ctx context.Context, input []float32, typ GGMLType, packed []byte) (float64, error) {
	elements := int64(len(input))
	wantBytes, err := GGMLTensorBytes(typ, elements)
	if err != nil {
		return 0, err
	}
	if int64(len(packed)) != wantBytes {
		return 0, fmt.Errorf("%w: GGML type %s payload is %d bytes, want %d", errs.ErrInvalidSerialization, typ, len(packed), wantBytes)
	}
	info := ggmlTypeInfos[typ]
	var total float64
	var blockValues [256]float32
	if info.blockElems > int64(len(blockValues)) {
		return 0, fmt.Errorf("%w: GGML type %s block elements %d exceed dot buffer", errs.ErrInvalidArgument, typ, info.blockElems)
	}
	for start := int64(0); start < elements; start += info.blockElems {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		blockStart := start / info.blockElems * info.blockBytes
		segment := blockValues[:info.blockElems]
		if err := decodeGGMLBlock(typ, packed[blockStart:blockStart+info.blockBytes], segment); err != nil {
			return 0, err
		}
		for i, value := range segment {
			total += float64(input[start+int64(i)]) * float64(value)
		}
	}
	return total, nil
}

func decodeGGMLBlock(typ GGMLType, block []byte, out []float32) error {
	info, ok := ggmlTypeInfos[typ]
	if !ok {
		return fmt.Errorf("%w: GGML tensor type %d is not in the supported initial subset", errs.ErrUnsupportedOperation, uint32(typ))
	}
	if !info.decodable {
		return fmt.Errorf("%w: GGML type %s is size-registered for parsing but has no decoder in the initial subset", errs.ErrUnsupportedOperation, typ)
	}
	if int64(len(block)) != info.blockBytes || int64(len(out)) != info.blockElems {
		return fmt.Errorf("%w: GGML block for %s has %d bytes and %d outputs", errs.ErrInvalidArgument, typ, len(block), len(out))
	}
	switch typ {
	case GGMLTypeF32:
		out[0] = math.Float32frombits(binary.LittleEndian.Uint32(block))
	case GGMLTypeF16:
		out[0] = ggmlHalfToFloat32(binary.LittleEndian.Uint16(block))
	case GGMLTypeBF16:
		// Bfloat16 memakai eksponen dan tanda yang sama dengan float32;
		// pergeseran 16 bit adalah konversi eksak untuk nilai normal,
		// subnormal, nol bertanda, Inf, dan payload NaN (seluruhnya
		// menjadi bit float32 dengan mantisa rendah nol).
		out[0] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(block)) << 16)
	case GGMLTypeQ4_0:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		for i := 0; i < 16; i++ {
			b := block[2+i]
			out[i] = scale * float32(int(b&0x0f)-8)
			out[i+16] = scale * float32(int(b>>4)-8)
		}
	case GGMLTypeQ4_1:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
		for i := 0; i < 16; i++ {
			b := block[4+i]
			out[i] = scale*float32(b&0x0f) + minimum
			out[i+16] = scale*float32(b>>4) + minimum
		}
	case GGMLTypeQ5_0:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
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
	case GGMLTypeQ5_1:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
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
	case GGMLTypeQ8_0:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		for i := 0; i < 32; i++ {
			out[i] = scale * float32(int8(block[2+i]))
		}
	case GGMLTypeQ8_1:
		scale := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		minimum := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))
		for i := 0; i < 32; i++ {
			out[i] = scale*float32(int8(block[4+i])) + minimum
		}
	case GGMLTypeQ6_K:
		return decodeQ6KBlock(block, out)
	}
	return nil
}
