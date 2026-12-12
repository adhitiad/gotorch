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

// NF4Quantiles adalah 16 nilai kuantil dari distribusi normal standar yang
// digunakan oleh format NF4 (NormalFloat 4-bit, dari paper QLoRA). Nilai
// ini dihasilkan sebagai kuantil Φ⁻¹((k + 0.5) / 16) untuk k = 0..15,
// diurutkan dari negatif ke positif.
var NF4Quantiles = [16]float32{
	-1.0,
	-0.6961928,
	-0.5250681,
	-0.3877357,
	-0.2671793,
	-0.1522303,
	-0.0395659,
	0.0827957,
	0.2161336,
	0.3697031,
	0.5532649,
	0.7913715,
	1.1188344,
	1.5847194,
	2.4269537,
	5.903932,
}

// nf4NibbleToFloat32 mengonversi nibble NF4 [0, 15] ke nilai float32.
func nf4NibbleToFloat32(nib uint8) float32 {
	return NF4Quantiles[nib]
}

// float32ToNF4Nibble mengonversi nilai float32 (dalam rentang [-1, 1] setelah
// normalisasi absmax) ke indeks nibble NF4 terdekat [0, 15].
func float32ToNF4Nibble(v float32) uint8 {
	bestIdx := uint8(0)
	bestDist := math_abs32(v - NF4Quantiles[0])
	for i := 1; i < 16; i++ {
		dist := math_abs32(v - NF4Quantiles[i])
		if dist < bestDist {
			bestDist = dist
			bestIdx = uint8(i)
		}
	}
	return bestIdx
}

// math_abs32 adalah helper absolut float32.
func math_abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// NF4BlockParams menyimpan metadata kuantisasi NF4 untuk satu block:
// absmax (skalar) dan jumlah elemen dalam block.
type NF4BlockParams struct {
	// Absmax adalah nilai absolut maksimum dari elemen dalam block, digunakan
	// sebagai skalar: nilai asli ≈ absmax * nf4_quantile[nibble].
	Absmax float32
}

// NF4BlockedTensor adalah representasi tensor yang dikuantisasi dengan NF4
// secara blockwise. Setiap block memiliki absmax-nya sendiri, dan data
// tersimpan sebagai packed nibble (2 nilai per byte).
type NF4BlockedTensor struct {
	// Dims adalah dimensi asli tensor (sebelum dikuantisasi).
	Dims []int64
	// BlockSize adalah jumlah elemen per block (harus membagi numel secara
	// merata, atau block terakhir boleh lebih kecil).
	BlockSize int64
	// Absmaxes berisi absmax per block. Jumlahnya = ceil(numel / BlockSize).
	Absmaxes []float32
	// Packed berisi nibble NF4 yang dipack, 2 nilai per byte.
	// Jumlah byte = ceil(numel / 2).
	Packed []uint8
}

// Numel mengembalikan jumlah elemen asli dari Dims. Overflow
// dijenuhkan ke MaxInt64 (tidak pernah wrap negatif); jalur decode
// memakai checkedBlockedNumel untuk menolak overflow secara eksplisit.
func (t *NF4BlockedTensor) Numel() int64 {
	return saturatingBlockedNumel(t.Dims)
}

// NumBlocks mengembalikan jumlah block.
func (t *NF4BlockedTensor) NumBlocks() int64 {
	if t.BlockSize <= 0 {
		return 0
	}
	return blockedCeilBlocks(t.Numel(), t.BlockSize)
}

// QuantizeNF4Blocked mengonversi tensor float32 ke representasi NF4
// blockwise. Setiap block dikuantisasi dengan absmax-nya sendiri. Output
// adalah *NF4BlockedTensor yang menyimpan packed nibble dan absmax per block.
func QuantizeNF4Blocked(t *tensor.Tensor, blockSize int64) (*NF4BlockedTensor, error) {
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
		return nil, fmt.Errorf("%w: NF4 quantization requires float32 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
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
			return nil, fmt.Errorf("%w: NF4 quantization requires finite values", errs.ErrInvalidArgument)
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

		// Kuantisasi setiap elemen dalam block. Rasio dihitung dalam
		// float64: resiprokal float32 1/absmax overflow ke +Inf untuk
		// absmax subnormal (< ~2.9e-39), yang membalik tanda elemen
		// maksimum dan mengubah nol menjadi NaN. Rasio float64 selalu
		// berada di [-1, 1] sehingga aman dikembalikan ke float32.
		for i := start; i < end; i++ {
			var normalized float32
			if absmax > 0 {
				normalized = float32(float64(values[i]) / float64(absmax))
			} else {
				normalized = values[i]
			}
			nib := float32ToNF4Nibble(normalized)
			byteIdx := i / 2
			if i%2 == 0 {
				// High nibble.
				packed[byteIdx] = (nib << 4) | (packed[byteIdx] & 0x0F)
			} else {
				// Low nibble.
				packed[byteIdx] = (packed[byteIdx] & 0xF0) | nib
			}
		}
	}

	return &NF4BlockedTensor{
		Dims:      dims,
		BlockSize: blockSize,
		Absmaxes:  absmaxes,
		Packed:    packed,
	}, nil
}

// DequantizeNF4Blocked mengonversi *NF4BlockedTensor kembali ke tensor
// float32 dengan dimensi asli.
func DequantizeNF4Blocked(nt *NF4BlockedTensor) (*tensor.Tensor, error) {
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
		return nil, fmt.Errorf("%w: NF4 dequantize of %d elements exceeds allocation limit %d bytes", errs.ErrResourceExhausted, numel, storage.MaxAllocationBytes)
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
			values[i] = absmax * nf4NibbleToFloat32(nib)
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

// QuantizeNF4Tensor mengonversi tensor float32 ke *NF4BlockedTensor dengan
// blockSize yang diberikan, kemudian dekuantisasi kembali ke tensor float32
// untuk memeriksa akurasi numerik (digunakan untuk pengujian referensi).
func QuantizeNF4Tensor(t *tensor.Tensor, blockSize int64) (*tensor.Tensor, error) {
	nt, err := QuantizeNF4Blocked(t, blockSize)
	if err != nil {
		return nil, err
	}
	return DequantizeNF4Blocked(nt)
}
