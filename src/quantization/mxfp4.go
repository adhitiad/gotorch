package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// MXFP4 adalah format microscaling OCP: elemen E2M1 (1 bit tanda, 2 bit
// eksponen bias 1, 1 bit mantissa; nilai {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4,
// ±6} — tidak ada Infinity/NaN) dikelompokkan dalam blok 32 elemen pada
// dimensi terakhir dengan satu skala bersama E8M0 (pangkat dua,
// byte eksponen bias 127; 0xFF adalah pola NaN terlarang) per blok.
// Ini format yang berbeda dari FP4 blocked TASK_4 milik GoTorch, yang
// skala per-bloknya bukan eksponen microscaling.
//
// mxfp4E2M1Values adalah LUT magnitude E2M1 per kode 4-bit termasuk bit
// tanda (indeks 8 adalah -0.0).
var mxfp4E2M1Values = [16]float32{
	0, 0.5, 1, 1.5, 2, 3, 4, 6,
	math.Float32frombits(0x80000000), -0.5, -1, -1.5, -2, -3, -4, -6,
}

// DecodeE2M1Value mendekode satu kode E2M1 4-bit menjadi float32.
func DecodeE2M1Value(code uint8) float32 {
	return mxfp4E2M1Values[code&0x0F]
}

// DecodeE8M0Scale mendekode satu byte skala E8M0. Byte 0xFF adalah pola
// NaN terlarang pada spesifikasi OCP dan mengembalikan ok=false.
func DecodeE8M0Scale(raw uint8) (float32, bool) {
	if raw == 0xFF {
		return 0, false
	}
	return float32(math.Ldexp(1, int(raw)-127)), true
}

// MXFP4Config mengontrol dekuantisasi MXFP4. InFeatures nol berarti
// diturunkan persis dari bentuk tensor terpaket (in = packedCols*2,
// dengan syarat habis dibagi 32); nilai positif menyatakan jumlah kolom
// logis termasuk kemungkinan grup parsial terakhir.
type MXFP4Config struct {
	InFeatures int64 `json:"in_features,omitempty"`
}

// DequantizeMXFP4Weight mendekode satu bobot Linear MXFP4 menjadi tensor
// float32 [out, in]:
//   - packed: Uint8 [out, ceil(in/2)], dua elemen E2M1 per byte,
//     nibble rendah lebih dulu (elemen genap), nibble tinggi kedua.
//   - scales: Uint8 [out, ceil(in/32)] byte E8M0 per blok 32 kolom.
//
// Nilai adalah E2M1(code) * 2^(scaleByte-127) dihitung dalam float32
// lewat math.Ldexp pada float64 lalu dikonversi — hasil eksak untuk semua
// kode dan skala yang terwakili. Byte skala 0xFF (NaN terlarang OCP)
// ditolak. Bila InFeatures dinyatakan, nibble padding pada byte/grup
// terakhir diabaikan. Ownership: hasil owned (pemanggil menutupnya tepat
// sekali); input borrowed. Pada error tidak ada tensor yang dikembalikan.
func DequantizeMXFP4Weight(packed, scales *tensor.Tensor, cfg MXFP4Config) (*tensor.Tensor, error) {
	if packed == nil || scales == nil {
		return nil, fmt.Errorf("%w: MXFP4 packed weights and scales are required", errs.ErrInvalidArgument)
	}
	if cfg.InFeatures < 0 {
		return nil, fmt.Errorf("%w: MXFP4 in features %d must not be negative", errs.ErrInvalidArgument, cfg.InFeatures)
	}
	packedValues, packedDims, err := mxfp4Uint8Values("packed", packed)
	if err != nil {
		return nil, err
	}
	scaleValues, scaleDims, err := mxfp4Uint8Values("scales", scales)
	if err != nil {
		return nil, err
	}
	if len(packedDims) != 2 || len(scaleDims) != 2 {
		return nil, fmt.Errorf("%w: MXFP4 packed shape %v and scales shape %v must both be rank 2", errs.ErrInvalidArgument, packedDims, scaleDims)
	}
	outFeatures, packedCols := packedDims[0], packedDims[1]
	if scaleDims[0] != outFeatures {
		return nil, fmt.Errorf("%w: MXFP4 scales shape %v does not match packed out features %d", errs.ErrInvalidArgument, scaleDims, outFeatures)
	}
	if outFeatures <= 0 || packedCols <= 0 {
		return nil, fmt.Errorf("%w: MXFP4 packed shape %v is invalid", errs.ErrInvalidArgument, packedDims)
	}
	inFeatures := cfg.InFeatures
	if inFeatures == 0 {
		inFeatures = packedCols * 2
	}
	wantPackedCols := (inFeatures + 1) / 2
	wantScaleCols := (inFeatures + 31) / 32
	if packedCols != wantPackedCols || scaleDims[1] != wantScaleCols {
		return nil, fmt.Errorf("%w: MXFP4 packed shape %v and scales shape %v do not match in features %d (want packed cols %d, scale cols %d)",
			errs.ErrInvalidArgument, packedDims, scaleDims, inFeatures, wantPackedCols, wantScaleCols)
	}
	for row := int64(0); row < outFeatures; row++ {
		for group := int64(0); group < wantScaleCols; group++ {
			if scaleValues[row*wantScaleCols+group] == 0xFF {
				return nil, fmt.Errorf("%w: MXFP4 scale byte 0xFF at row %d group %d is the forbidden OCP NaN encoding", errs.ErrInvalidArgument, row, group)
			}
		}
	}
	outCount, err := checkedFloat32Count(outFeatures, inFeatures, "MXFP4 dequantize")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)
	for row := int64(0); row < outFeatures; row++ {
		for col := int64(0); col < inFeatures; col++ {
			byteIndex := row*packedCols + col/2
			word := packedValues[byteIndex]
			var code uint8
			if col%2 == 0 {
				code = word & 0x0F
			} else {
				code = word >> 4
			}
			scaleByte := scaleValues[row*wantScaleCols+col/32]
			scale := float32(math.Ldexp(1, int(scaleByte)-127))
			out[row*inFeatures+col] = DecodeE2M1Value(code) * scale
		}
	}
	return tensor.From(out, outFeatures, inFeatures)
}

func mxfp4Uint8Values(name string, value *tensor.Tensor) ([]uint8, []int64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, nil, fmt.Errorf("MXFP4 %s: %w", name, err)
	}
	if metadata.DType() != dtype.Uint8 {
		return nil, nil, fmt.Errorf("%w: MXFP4 %s dtype %s, want uint8 storage", errs.ErrUnsupportedDType, metadata.DType(), name)
	}
	values, err := tensor.Read[uint8](value)
	if err != nil {
		return nil, nil, fmt.Errorf("MXFP4 %s: %w", name, err)
	}
	return values, metadata.Shape().Dims(), nil
}
