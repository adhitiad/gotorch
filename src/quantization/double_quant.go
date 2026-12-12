// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// DoubleQuantVersion adalah versi format double quantization.
const DoubleQuantVersion uint32 = 1

// DoubleQuantizedBlock adalah satu block bobot yang dikuantisasi dua kali:
// bobot asli dikuantisasi ke int8 (skala absmax block), lalu skala-sknala
// blok tersebut dikuantisasi kembali ke float8-eksponen (disimpan sebagai
// float32 untuk simpelnya, dengan metadata versi).
type DoubleQuantizedBlock struct {
	// WeightInt8 adalah bobot yang telah dikuantisasi ke int8.
	WeightInt8 []int8
	// WeightScale adalah skala block (float32) sebelum double quant.
	WeightScale float32
	// ScaleQuantized adalah skala block setelah kuantisasi kedua (uint8,
	// 0-255) dengan skala global absmax dari semua block scale.
	ScaleQuantized uint8
}

// DoubleQuantParams menyimpan metadata double quantization untuk seluruh
// tensor.
type DoubleQuantParams struct {
	// Version adalah versi format.
	Version uint32
	// BlockSize adalah jumlah elemen per block bobot.
	BlockSize int64
	// NumBlocks adalah jumlah block.
	NumBlocks int64
	// ScaleAbsmax adalah absmax dari semua WeightScale (untuk dequantisasi
	// skala quantized kembali ke float32).
	ScaleAbsmax float32
	// ScaleQuantized adalah semua skala block setelah kuantisasi kedua,
	// panjang = NumBlocks.
	ScaleQuantized []uint8
	// WeightInt8 adalah semua bobot int8, panjang = numel.
	WeightInt8 []int8
}

// Validate memastikan parameter double quantization konsisten.
func (p DoubleQuantParams) Validate(numel int64) error {
	if p.Version != DoubleQuantVersion {
		return fmt.Errorf("%w: unsupported double quant version %d, want %d", errs.ErrInvalidArgument, p.Version, DoubleQuantVersion)
	}
	if p.BlockSize <= 0 {
		return fmt.Errorf("%w: block size must be positive, got %d", errs.ErrInvalidArgument, p.BlockSize)
	}
	// NumBlocks == 0 hanya sah untuk numel == 0 (tensor kosong);
	// kasus lain tertangkap oleh pemeriksaan kesamaan dengan
	// jumlah blok yang diharapkan di bawah.
	expectedBlocks := blockedCeilBlocks(numel, p.BlockSize)
	if p.NumBlocks != expectedBlocks {
		return fmt.Errorf("%w: num blocks %d != expected %d for numel %d and block size %d", errs.ErrInvalidArgument, p.NumBlocks, expectedBlocks, numel, p.BlockSize)
	}
	if int64(len(p.ScaleQuantized)) != p.NumBlocks {
		return fmt.Errorf("%w: scale quantized length %d != num blocks %d", errs.ErrInvalidArgument, len(p.ScaleQuantized), p.NumBlocks)
	}
	if int64(len(p.WeightInt8)) != numel {
		return fmt.Errorf("%w: weight int8 length %d != numel %d", errs.ErrInvalidArgument, len(p.WeightInt8), numel)
	}
	if !(p.ScaleAbsmax > 0) || math.IsInf(float64(p.ScaleAbsmax), 1) {
		return fmt.Errorf("%w: scale absmax must be positive and finite, got %g", errs.ErrInvalidArgument, p.ScaleAbsmax)
	}
	return nil
}

// DoubleQuantize mengonversi tensor float32 ke representasi double
// quantization: bobot per block dikuantisasi ke int8 dengan absmax block,
// lalu skala block dikuantisasi ke uint8 dengan absmax global dari semua
// skala block.
func DoubleQuantize(t *tensor.Tensor, blockSize int64) (*DoubleQuantParams, error) {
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
		return nil, fmt.Errorf("%w: double quantization requires float32 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	numel, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	values, err := tensor.Read[float32](t)
	if err != nil {
		return nil, err
	}

	numBlocks := blockedCeilBlocks(numel, blockSize)
	weightInt8 := make([]int8, numel)
	scaleQuantized := make([]uint8, numBlocks)

	// Langkah 1: kuantisasi bobot per block ke int8.
	blockScales := make([]float32, numBlocks)
	for b := int64(0); b < numBlocks; b++ {
		start := b * blockSize
		end := start + blockSize
		if end > numel {
			end = numel
		}
		// Absmax block.
		absmax := float32(0)
		for i := start; i < end; i++ {
			if a := math_abs32(values[i]); a > absmax {
				absmax = a
			}
		}
		blockScales[b] = absmax

		// Kuantisasi bobot block ke int8: q = round(w / (absmax/127)).
		// Skala kuantisasi dihitung dalam float64: absmax subnormal
		// float32 dibagi 127 underflow ke 0 pada float32 (regresi B10).
		quantScale := float64(absmax) / 127.0
		if quantScale == 0 {
			quantScale = 1
		}
		for i := start; i < end; i++ {
			q := saturateRoundToInt64(float64(values[i]) / float64(quantScale))
			if q < Int8Min {
				q = Int8Min
			}
			if q > Int8Max {
				q = Int8Max
			}
			weightInt8[i] = int8(q)
		}
	}

	// Langkah 2: hitung absmax global dari semua block scale.
	scaleAbsmax := float32(0)
	for _, s := range blockScales {
		if a := math_abs32(s); a > scaleAbsmax {
			scaleAbsmax = a
		}
	}
	if scaleAbsmax == 0 {
		scaleAbsmax = 1
	}

	// Langkah 3: kuantisasi skala block ke uint8: sq = round(s / (scaleAbsmax/255)).
	// Dalam float64 agar scaleAbsmax subnormal tidak underflow ke 0.
	scaleQuantScale := float64(scaleAbsmax) / 255.0
	for b := int64(0); b < numBlocks; b++ {
		sq := saturateRoundToInt64(float64(blockScales[b]) / float64(scaleQuantScale))
		if sq < 0 {
			sq = 0
		}
		if sq > 255 {
			sq = 255
		}
		scaleQuantized[b] = uint8(sq)
	}

	return &DoubleQuantParams{
		Version:        DoubleQuantVersion,
		BlockSize:      blockSize,
		NumBlocks:      numBlocks,
		ScaleAbsmax:    scaleAbsmax,
		ScaleQuantized: scaleQuantized,
		WeightInt8:     weightInt8,
	}, nil
}

// DoubleDequantize mengembalikan DoubleQuantParams ke tensor float32.
func DoubleDequantize(p *DoubleQuantParams, numel int64) (*tensor.Tensor, error) {
	if p == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := p.Validate(numel); err != nil {
		return nil, err
	}

	// Dequantisasi skala block: s = sq * (scaleAbsmax / 255), dalam
	// float64 agar skala subnormal tidak underflow ke 0 sebelum
	// produk akhir dikonversi sekali ke float32.
	scaleQuantScale := float64(p.ScaleAbsmax) / 255.0
	blockScales := make([]float64, p.NumBlocks)
	for b := int64(0); b < p.NumBlocks; b++ {
		blockScales[b] = float64(p.ScaleQuantized[b]) * scaleQuantScale
	}

	// Dequantisasi bobot: w = q * (blockScale / 127).
	values := make([]float32, numel)
	for b := int64(0); b < p.NumBlocks; b++ {
		start := b * p.BlockSize
		end := start + p.BlockSize
		if end > numel {
			end = numel
		}
		quantScale := blockScales[b] / 127.0
		for i := start; i < end; i++ {
			values[i] = float32(float64(p.WeightInt8[i]) * quantScale)
		}
	}

	out, err := tensor.NewTensor(dtype.Float32, numel)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, values); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// MarshalBinary menyandikan DoubleQuantParams menjadi format biner:
// [version:4][blockSize:8][numBlocks:8][scaleAbsmax:4][scaleQuantized:n][weightInt8:n]
func (p *DoubleQuantParams) MarshalBinary() ([]byte, error) {
	if p == nil {
		return nil, errs.ErrInvalidArgument
	}
	// Tolak params tidak valid pada waktu tulis, simetris dengan
	// QuantParams.MarshalBinary dan UnmarshalBinary di bawah
	// (regresi D5-6): jangan menulis artefak yang tidak terbaca.
	if err := p.Validate(int64(len(p.WeightInt8))); err != nil {
		return nil, err
	}
	buf := make([]byte, 0, 4+8+8+4+len(p.ScaleQuantized)+len(p.WeightInt8))
	buf = binary.LittleEndian.AppendUint32(buf, p.Version)
	buf = binary.LittleEndian.AppendUint64(buf, uint64(p.BlockSize))
	buf = binary.LittleEndian.AppendUint64(buf, uint64(p.NumBlocks))
	buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(p.ScaleAbsmax))
	buf = append(buf, p.ScaleQuantized...)
	for _, w := range p.WeightInt8 {
		buf = append(buf, byte(w))
	}
	return buf, nil
}

// UnmarshalBinary mendekode DoubleQuantParams dari format biner.
func (p *DoubleQuantParams) UnmarshalBinary(data []byte) error {
	if p == nil {
		return errs.ErrInvalidArgument
	}
	if len(data) < 4+8+8+4 {
		return fmt.Errorf("%w: double quant binary too short: %d bytes", errs.ErrInvalidSerialization, len(data))
	}
	// Decode ke variabel lokal dan commit ke receiver hanya setelah seluruh
	// validasi lolos, sehingga kegagalan tidak memutasi receiver secara parsial.
	offset := 0
	version := binary.LittleEndian.Uint32(data[offset:])
	offset += 4
	if version != DoubleQuantVersion {
		return fmt.Errorf("%w: unsupported double quant version %d, want %d", errs.ErrUnsupportedSerializationVersion, version, DoubleQuantVersion)
	}
	blockSize := int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	numBlocks := int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	scaleAbsmax := math.Float32frombits(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4

	// numBlocks == 0 sah hanya untuk payload bobot kosong; Validate
	// pada decoded di bawah menegakkan kesesuaian itu. Negatif
	// (bit tanda uint64) tetap ditolak di header.
	if blockSize <= 0 || blockSize > 1<<62 || numBlocks < 0 {
		return fmt.Errorf("%w: invalid double quant header", errs.ErrInvalidSerialization)
	}
	remaining := int64(len(data) - offset)
	if numBlocks > remaining {
		return fmt.Errorf("%w: truncated scale quantized data", errs.ErrInvalidSerialization)
	}
	expectedScaleLen := int(numBlocks)
	scaleQuantized := make([]uint8, expectedScaleLen)
	copy(scaleQuantized, data[offset:offset+expectedScaleLen])
	offset += expectedScaleLen

	weightBytes := data[offset:]
	weightInt8 := make([]int8, len(weightBytes))
	for i, b := range weightBytes {
		weightInt8[i] = int8(b)
	}
	decoded := DoubleQuantParams{
		Version:        version,
		BlockSize:      blockSize,
		NumBlocks:      numBlocks,
		ScaleAbsmax:    scaleAbsmax,
		ScaleQuantized: scaleQuantized,
		WeightInt8:     weightInt8,
	}
	// numel adalah panjang bobot itu sendiri; Validate memeriksa konsistensi
	// blok terhadap BlockSize (termasuk overflow (numel+BlockSize-1) hanya
	// aman karena numel sejati dibatasi panjang data).
	if err := decoded.Validate(int64(len(weightInt8))); err != nil {
		return fmt.Errorf("%w: inconsistent double quant params: %w", errs.ErrInvalidSerialization, err)
	}
	*p = decoded
	return nil
}
