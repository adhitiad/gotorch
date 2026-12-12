package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// FP8Format menyatakan format floating-point 8-bit yang berbeda secara
// eksplisit (T41.6). Tidak ada dtype FP8 generik di GoTorch: format selalu
// dinyatakan pemanggil, dan tensor terpaket disimpan sebagai Uint8.
type FP8Format int

const (
	// FP8E4M3FN adalah OCP FP8 E4M3FN: 1 bit tanda, 4 bit eksponen
	// (bias 7), 3 bit mantissa. Tidak ada Infinity; satu-satunya pola
	// NaN adalah tanda×1111×111 (0x7F/0xFF). Nilai normal maksimum 448.
	FP8E4M3FN FP8Format = iota + 1
	// FP8E5M2 adalah format bergaya IEEE: 1 bit tanda, 5 bit eksponen
	// (bias 15), 2 bit mantissa. Eksponen semua-1 adalah Infinity
	// (mantissa 0) atau NaN (mantissa bukan nol).
	FP8E5M2
)

func (f FP8Format) String() string {
	switch f {
	case FP8E4M3FN:
		return "e4m3fn"
	case FP8E5M2:
		return "e5m2"
	default:
		return fmt.Sprintf("unknown(%d)", int(f))
	}
}

// DecodeFP8ByteToFloat32 mendekode satu byte FP8 menjadi float32.
// Subnormal ditangani; E5M2 mempertahankan Inf/NaN bertanda; E4M3FN
// tidak memiliki Infinity (pola 0x7F/0xFF adalah NaN). Pembulatan tidak
// terlibat: semua nilai terwakili persis di float32.
func DecodeFP8ByteToFloat32(format FP8Format, value byte) (float32, error) {
	switch format {
	case FP8E4M3FN:
		return decodeFP8E4M3FN(value), nil
	case FP8E5M2:
		return decodeFP8E5M2(value), nil
	default:
		return 0, fmt.Errorf("%w: FP8 format %d is unsupported; only e4m3fn and e5m2 are implemented", errs.ErrUnsupportedOperation, int(format))
	}
}

func decodeFP8E4M3FN(value byte) float32 {
	sign := float32(1)
	if value&0x80 != 0 {
		sign = -1
	}
	exp := int(value>>3) & 0x0F
	mant := int(value & 0x07)
	if exp == 0x0F && mant == 0x07 {
		return math.Float32frombits(0x7FC00000)
	}
	if exp == 0 {
		// Subnormal: (mant/8) * 2^-6, termasuk nol (±0).
		return sign * float32(mant) * (1.0 / 512.0)
	}
	// Normal: (1 + mant/8) * 2^(exp-7). Eksponen 15 dengan mant<7 sah
	// dan mencapai maksimum 448 pada mant=6.
	factor := 1.0 + float32(mant)/8.0
	return sign * factor * float32(math.Ldexp(1, exp-7))
}

func decodeFP8E5M2(value byte) float32 {
	sign := float32(1)
	if value&0x80 != 0 {
		sign = -1
	}
	exp := int(value>>2) & 0x1F
	mant := int(value & 0x03)
	if exp == 0x1F {
		if mant == 0 {
			return sign * float32(math.Inf(1))
		}
		return math.Float32frombits(0x7FC00000)
	}
	if exp == 0 {
		// Subnormal: (mant/4) * 2^-14.
		return sign * float32(mant) * (1.0 / 65536.0)
	}
	factor := 1.0 + float32(mant)/4.0
	return sign * factor * float32(math.Ldexp(1, exp-15))
}

// DequantizeFP8Weight mendekode tensor bobot FP8 terpaket (Uint8, bentuk
// apa pun) menjadi tensor float32 dengan bentuk yang sama, mengalikan
// setiap elemen dengan scale skalar. Scale harus finite dan tidak
// negatif (nol menghasilkan semua nol); format tidak dikenal ditolak.
// Ownership: hasil owned (pemanggil menutupnya tepat sekali); input
// borrowed (tidak pernah ditutup fungsi ini). Pada error tidak ada
// tensor yang dikembalikan.
func DequantizeFP8Weight(packed *tensor.Tensor, scale float32, format FP8Format) (*tensor.Tensor, error) {
	if format != FP8E4M3FN && format != FP8E5M2 {
		return nil, fmt.Errorf("%w: FP8 format %s is unsupported; only e4m3fn and e5m2 are implemented", errs.ErrUnsupportedOperation, format)
	}
	if err := validateFP8Scale(scale); err != nil {
		return nil, err
	}
	if packed == nil {
		return nil, fmt.Errorf("%w: FP8 packed weight is required", errs.ErrInvalidArgument)
	}
	metadata, err := packed.Metadata()
	if err != nil {
		return nil, fmt.Errorf("FP8 packed weight: %w", err)
	}
	if metadata.DType() != dtype.Uint8 {
		return nil, fmt.Errorf("%w: FP8 packed weight dtype %s, want uint8 storage", errs.ErrUnsupportedDType, metadata.DType())
	}
	values, err := tensor.Read[uint8](packed)
	if err != nil {
		return nil, fmt.Errorf("FP8 packed weight: %w", err)
	}
	out := make([]float32, len(values))
	for i, raw := range values {
		decoded, err := DecodeFP8ByteToFloat32(format, raw)
		if err != nil {
			return nil, err
		}
		out[i] = decoded * scale
	}
	return tensor.From(out, metadata.Shape().Dims()...)
}

func validateFP8Scale(scale float32) error {
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return fmt.Errorf("%w: FP8 scale %v is not finite", errs.ErrInvalidArgument, scale)
	}
	if scale < 0 {
		return fmt.Errorf("%w: FP8 scale %v must not be negative", errs.ErrInvalidArgument, scale)
	}
	return nil
}
