// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// FP4E2M1Values adalah 16 nilai terwakili dari format FP4 E2M1 (1 sign bit,
// 2 exponent bits, 1 mantissa bit, bias = 1). Indeks 0-7 adalah positif,
// indeks 8-15 adalah negatif dari indeks 0-7.
//
// Bit layout: [sign(1)][exp(2)][mant(1)]
//
//	exp=0 (denormal): value = ±(mant/2) * 2^(1-1) = ±mant/2
//	exp=1 (normal):   value = ±(1 + mant/2) * 2^(1-1) = ±(1 + mant/2)
//	exp=2 (normal):   value = ±(1 + mant/2) * 2^(2-1) = ±2*(1 + mant/2)
//	exp=3:            inf/nan (diwakili sebagai +Inf / -Inf di indeks 14/15)
var FP4E2M1Values = [16]float32{
	0,                     // +0  (sign=0, exp=00, mant=0)
	0.5,                   // +0.5 (sign=0, exp=00, mant=1)
	1,                     // +1  (sign=0, exp=01, mant=0)
	1.5,                   // +1.5 (sign=0, exp=01, mant=1)
	2,                     // +2  (sign=0, exp=10, mant=0)
	3,                     // +3  (sign=0, exp=10, mant=1)
	float32(math.Inf(1)),  // +inf (sign=0, exp=11, mant=0)
	float32(math.NaN()),   // +nan (sign=0, exp=11, mant=1)
	0,                     // -0  (sign=1, exp=00, mant=0)
	-0.5,                  // -0.5 (sign=1, exp=00, mant=1)
	-1,                    // -1  (sign=1, exp=01, mant=0)
	-1.5,                  // -1.5 (sign=1, exp=01, mant=1)
	-2,                    // -2  (sign=1, exp=10, mant=0)
	-3,                    // -3  (sign=1, exp=10, mant=1)
	float32(math.Inf(-1)), // -inf (sign=1, exp=11, mant=0)
	float32(math.NaN()),   // -nan (sign=1, exp=11, mant=1)
}

// fp4NibbleToFloat32 mengonversi nibble FP4 [0, 15] ke nilai float32.
func fp4NibbleToFloat32(nib uint8) float32 {
	return FP4E2M1Values[nib]
}

// float32ToFP4Nibble mengonversi nilai float32 ke indeks nibble FP4 terdekat
// [0, 15]. Nilai di luar rentang representasi (±3) diclamp ke ±3. Inf/NaN
// dipetakan ke indeks 6/7 atau 14/15.
func float32ToFP4Nibble(v float32) uint8 {
	if math.IsNaN(float64(v)) {
		return 7 // +nan
	}
	if math.IsInf(float64(v), 1) {
		return 6 // +inf
	}
	if math.IsInf(float64(v), -1) {
		return 14 // -inf
	}
	if v >= 0 {
		bestIdx := uint8(0)
		bestDist := math_abs32(v - FP4E2M1Values[0])
		for i := 1; i < 8; i++ {
			dist := math_abs32(v - FP4E2M1Values[i])
			if dist < bestDist {
				bestDist = dist
				bestIdx = uint8(i)
			}
		}
		return bestIdx
	}
	// Negatif: cari indeks 8-15.
	bestIdx := uint8(8)
	bestDist := math_abs32(v - FP4E2M1Values[8])
	for i := 9; i < 16; i++ {
		dist := math_abs32(v - FP4E2M1Values[i])
		if dist < bestDist {
			bestDist = dist
			bestIdx = uint8(i)
		}
	}
	return bestIdx
}

// FP4BlockParams menyimpan metadata kuantisasi FP4 untuk satu block: absmax
// dan jumlah elemen.
type FP4BlockParams struct {
	// Absmax adalah nilai absolut maksimum dari elemen dalam block, digunakan
	// sebagai skalar: nilai asli ≈ absmax * fp4_value[nibble].
	Absmax float32
}

// FP4BlockedTensor adalah representasi tensor yang dikuantisasi dengan FP4
// secara blockwise. Setiap block memiliki absmax-nya sendiri, dan data
// tersimpan sebagai packed nibble (2 nilai per byte).
type FP4BlockedTensor struct {
	// Dims adalah dimensi asli tensor (sebelum dikuantisasi).
	Dims []int64
	// BlockSize adalah jumlah elemen per block.
	BlockSize int64
	// Absmaxes berisi absmax per block. Jumlahnya = ceil(numel / BlockSize).
	Absmaxes []float32
	// Packed berisi nibble FP4 yang dipack, 2 nilai per byte.
	// Jumlah byte = ceil(numel / 2).
	Packed []uint8
}

// Numel mengembalikan jumlah elemen asli dari Dims. Overflow
// dijenuhkan ke MaxInt64 (tidak pernah wrap negatif); jalur decode
// memakai checkedBlockedNumel untuk menolak overflow secara eksplisit.
func (t *FP4BlockedTensor) Numel() int64 {
	return saturatingBlockedNumel(t.Dims)
}

// NumBlocks mengembalikan jumlah block.
func (t *FP4BlockedTensor) NumBlocks() int64 {
	if t.BlockSize <= 0 {
		return 0
	}
	return blockedCeilBlocks(t.Numel(), t.BlockSize)
}

// QuantizeFP4Blocked mengonversi tensor float32 ke representasi FP4
// blockwise. Setiap block dikuantisasi dengan absmax-nya sendiri.
func QuantizeFP4Blocked(t *tensor.Tensor, blockSize int64) (*FP4BlockedTensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	if blockSize <= 0 {
		return nil, fmt.Errorf("%w: block size must be positive, got %d", errs.ErrInvalidArgument, blockSize)
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() != dtype.Float32 {
		return nil, fmt.Errorf("%w: FP4 quantization requires float32 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	dims := meta.Shape().Dims()
	numel, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	values, err := tensor.Read[float32](t)
	if err != nil {
		return nil, err
	}
	for _, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("%w: FP4 quantization requires finite values", errs.ErrInvalidArgument)
		}
	}

	numBlocks := blockedCeilBlocks(numel, blockSize)
	absmaxes := make([]float32, numBlocks)
	packedLen := (numel + 1) / 2
	packed := make([]uint8, packedLen)

	for b := int64(0); b < numBlocks; b++ {
		start := b * blockSize
		end := start + blockSize
		if end > numel {
			end = numel
		}
		// Hitung absmax untuk block ini.
		absmax := float32(0)
		for i := start; i < end; i++ {
			if a := math_abs32(values[i]); a > absmax {
				absmax = a
			}
		}
		absmaxes[b] = absmax

		// Rasio via float64 (alasan sama dengan NF4): resiprokal
		// float32 overflow ke +Inf untuk absmax subnormal.
		for i := start; i < end; i++ {
			var normalized float32
			if absmax > 0 {
				normalized = float32(float64(values[i]) / float64(absmax))
			} else {
				normalized = values[i]
			}
			// Clamp ke rentang FP4 [0, 3] untuk nilai positif dan [-3, 0]
			// untuk negatif.
			if normalized > 3 {
				normalized = 3
			}
			if normalized < -3 {
				normalized = -3
			}
			nib := float32ToFP4Nibble(normalized)
			byteIdx := i / 2
			if i%2 == 0 {
				packed[byteIdx] = (nib << 4) | (packed[byteIdx] & 0x0F)
			} else {
				packed[byteIdx] = (packed[byteIdx] & 0xF0) | nib
			}
		}
	}

	return &FP4BlockedTensor{
		Dims:      dims,
		BlockSize: blockSize,
		Absmaxes:  absmaxes,
		Packed:    packed,
	}, nil
}

// DequantizeFP4Blocked mengonversi *FP4BlockedTensor kembali ke tensor
// float32 dengan dimensi asli.
func DequantizeFP4Blocked(nt *FP4BlockedTensor) (*tensor.Tensor, error) {
	if nt == nil {
		return nil, errs.ErrInvalidArgument
	}
	if nt.BlockSize <= 0 {
		return nil, fmt.Errorf("%w: invalid block size %d", errs.ErrInvalidArgument, nt.BlockSize)
	}
	numel, err := checkedBlockedNumel(nt.Dims)
	if err != nil {
		return nil, err
	}
	if numel > storage.MaxAllocationBytes/4 {
		return nil, fmt.Errorf("%w: FP4 dequantize of %d elements exceeds allocation limit %d bytes", errs.ErrResourceExhausted, numel, storage.MaxAllocationBytes)
	}
	numBlocks := blockedCeilBlocks(numel, nt.BlockSize)
	if int64(len(nt.Absmaxes)) != numBlocks {
		return nil, fmt.Errorf("%w: absmaxes length %d != num blocks %d", errs.ErrInvalidArgument, len(nt.Absmaxes), numBlocks)
	}
	packedLen := (numel + 1) / 2
	if int64(len(nt.Packed)) != packedLen {
		return nil, fmt.Errorf("%w: packed length %d != expected %d", errs.ErrInvalidArgument, len(nt.Packed), packedLen)
	}

	values := make([]float32, numel)
	for b := int64(0); b < numBlocks; b++ {
		start := b * nt.BlockSize
		end := start + nt.BlockSize
		if end > numel {
			end = numel
		}
		absmax := nt.Absmaxes[b]
		for i := start; i < end; i++ {
			byteIdx := i / 2
			var nib uint8
			if i%2 == 0 {
				nib = nt.Packed[byteIdx] >> 4
			} else {
				nib = nt.Packed[byteIdx] & 0x0F
			}
			values[i] = absmax * fp4NibbleToFloat32(nib)
		}
	}

	out, err := tensor.NewTensor(dtype.Float32, nt.Dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, values); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// QuantizeFP4Tensor mengonversi tensor float32 ke *FP4BlockedTensor dengan
// blockSize yang diberikan, kemudian dekuantisasi kembali ke tensor float32
// untuk memeriksa akurasi numerik (digunakan untuk pengujian referensi).
func QuantizeFP4Tensor(t *tensor.Tensor, blockSize int64) (*tensor.Tensor, error) {
	nt, err := QuantizeFP4Blocked(t, blockSize)
	if err != nil {
		return nil, err
	}
	return DequantizeFP4Blocked(nt)
}
