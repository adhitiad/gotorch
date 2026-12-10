package tensor

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Cast membuat tensor baru dengan dtype target dan menyalin nilai logis sumber
// secara eksplisit. Konversi tidak pernah in-place dan tidak mengubah sumber.
// Konversi yang lossy (mis. float64->float16, float->int truncation, overflow
// integer saat target lebih sempit) diizinkan hanya melalui Cast; tidak ada
// coercion diam-diam di path operasi lain.
func Cast(src *Tensor, target dtype.DType) (*Tensor, error) {
	if src == nil {
		return nil, errs.ErrInvalidArgument
	}
	if !target.Valid() {
		return nil, fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, target)
	}
	meta, err := src.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() == target {
		return src.Copy()
	}
	values, err := readAsFloat64(src, meta.DType())
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	out, err := NewTensor(target, dims...)
	if err != nil {
		return nil, err
	}
	if err := writeFromFloat64(out, target, values); err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

func readAsFloat64(src *Tensor, dt dtype.DType) ([]float64, error) {
	switch dt {
	case dtype.Bool:
		v, err := Read[bool](src)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			if x {
				out[i] = 1
			}
		}
		return out, nil
	case dtype.Int8:
		v, err := Read[int8](src)
		if err != nil {
			return nil, err
		}
		return intsToFloat64(v), nil
	case dtype.Int16:
		v, err := Read[int16](src)
		if err != nil {
			return nil, err
		}
		return intsToFloat64(v), nil
	case dtype.Int32:
		v, err := Read[int32](src)
		if err != nil {
			return nil, err
		}
		return intsToFloat64(v), nil
	case dtype.Int64:
		v, err := Read[int64](src)
		if err != nil {
			return nil, err
		}
		return intsToFloat64(v), nil
	case dtype.Uint8:
		v, err := Read[uint8](src)
		if err != nil {
			return nil, err
		}
		return uintsToFloat64(v), nil
	case dtype.Uint16:
		v, err := Read[uint16](src)
		if err != nil {
			return nil, err
		}
		return uintsToFloat64(v), nil
	case dtype.Uint32:
		v, err := Read[uint32](src)
		if err != nil {
			return nil, err
		}
		return uintsToFloat64(v), nil
	case dtype.Uint64:
		v, err := Read[uint64](src)
		if err != nil {
			return nil, err
		}
		return uintsToFloat64(v), nil
	case dtype.Float16:
		v, err := Read[Float16Bits](src)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(Float16BitsToFloat32(x))
		}
		return out, nil
	case dtype.BFloat16:
		v, err := Read[BFloat16Bits](src)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(BFloat16BitsToFloat32(x))
		}
		return out, nil
	case dtype.Float32:
		v, err := Read[float32](src)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(x)
		}
		return out, nil
	case dtype.Float64:
		return Read[float64](src)
	case dtype.Complex64, dtype.Complex128:
		return nil, fmt.Errorf("%w: cast from %s is not supported", errs.ErrUnsupportedDType, dt)
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

func intsToFloat64[T ~int8 | ~int16 | ~int32 | ~int64](v []T) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func uintsToFloat64[T ~uint8 | ~uint16 | ~uint32 | ~uint64](v []T) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func writeFromFloat64(dst *Tensor, dt dtype.DType, values []float64) error {
	switch dt {
	case dtype.Bool:
		v := make([]bool, len(values))
		for i, x := range values {
			v[i] = x != 0 && !math.IsNaN(x)
		}
		return Write(dst, v)
	case dtype.Int8:
		v := make([]int8, len(values))
		for i, x := range values {
			v[i] = int8(saturatingInt(x, math.MinInt8, math.MaxInt8))
		}
		return Write(dst, v)
	case dtype.Int16:
		v := make([]int16, len(values))
		for i, x := range values {
			v[i] = int16(saturatingInt(x, math.MinInt16, math.MaxInt16))
		}
		return Write(dst, v)
	case dtype.Int32:
		v := make([]int32, len(values))
		for i, x := range values {
			v[i] = int32(saturatingInt(x, math.MinInt32, math.MaxInt32))
		}
		return Write(dst, v)
	case dtype.Int64:
		v := make([]int64, len(values))
		for i, x := range values {
			v[i] = saturatingInt(x, math.MinInt64, math.MaxInt64)
		}
		return Write(dst, v)
	case dtype.Uint8:
		v := make([]uint8, len(values))
		for i, x := range values {
			v[i] = uint8(saturatingUint(x, math.MaxUint8))
		}
		return Write(dst, v)
	case dtype.Uint16:
		v := make([]uint16, len(values))
		for i, x := range values {
			v[i] = uint16(saturatingUint(x, math.MaxUint16))
		}
		return Write(dst, v)
	case dtype.Uint32:
		v := make([]uint32, len(values))
		for i, x := range values {
			v[i] = uint32(saturatingUint(x, math.MaxUint32))
		}
		return Write(dst, v)
	case dtype.Uint64:
		v := make([]uint64, len(values))
		for i, x := range values {
			v[i] = saturatingUint(x, math.MaxUint64)
		}
		return Write(dst, v)
	case dtype.Float16:
		v := make([]Float16Bits, len(values))
		for i, x := range values {
			v[i] = Float32ToFloat16Bits(float32(x))
		}
		return Write(dst, v)
	case dtype.BFloat16:
		v := make([]BFloat16Bits, len(values))
		for i, x := range values {
			v[i] = Float32ToBFloat16Bits(float32(x))
		}
		return Write(dst, v)
	case dtype.Float32:
		v := make([]float32, len(values))
		for i, x := range values {
			v[i] = float32(x)
		}
		return Write(dst, v)
	case dtype.Float64:
		return Write(dst, values)
	case dtype.Complex64, dtype.Complex128:
		return fmt.Errorf("%w: cast to %s is not supported", errs.ErrUnsupportedDType, dt)
	default:
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

func saturatingInt(x float64, minV, maxV int64) int64 {
	if math.IsNaN(x) {
		return 0
	}
	// Batas 2^63 dipakai agar konversi float64->int64 tetap dalam rentang terdefinisi.
	if math.IsInf(x, 1) || x >= 0x1p63 {
		return maxV
	}
	if math.IsInf(x, -1) || x <= -0x1p63 {
		return minV
	}
	v := int64(math.Trunc(x))
	if v > maxV {
		return maxV
	}
	if v < minV {
		return minV
	}
	return v
}

func saturatingUint(x float64, maxV uint64) uint64 {
	if math.IsNaN(x) || math.IsInf(x, -1) || x <= 0 {
		return 0
	}
	// Batas 2^64 dipakai agar konversi float64->uint64 tetap dalam rentang terdefinisi.
	if math.IsInf(x, 1) || x >= 0x1p64 {
		return maxV
	}
	v := uint64(math.Trunc(x))
	if v > maxV {
		return maxV
	}
	return v
}

// Float32ToFloat16Bits mengonversi float32 ke bit pattern IEEE 754 binary16
// dengan pembulatan round-to-nearest-even. Overflow menjadi +/-Inf, nilai di
// bawah setengah subnormal terkecil menjadi nol bertanda, dan NaN menjadi
// quiet NaN.
func Float32ToFloat16Bits(v float32) Float16Bits {
	negative := math.Signbit(float64(v))
	a := math.Abs(float64(v))
	sign := uint16(0)
	if negative {
		sign = 1
	}
	if math.IsNaN(a) {
		return Float16Bits(sign<<15 | 0x7E00)
	}
	if a == 0 {
		return Float16Bits(sign << 15)
	}
	if math.IsInf(a, 0) {
		return Float16Bits(sign<<15 | 0x7C00)
	}
	if a < 0x1p-14 {
		scaled := math.RoundToEven(a * 0x1p24)
		if scaled == 0 {
			return Float16Bits(sign << 15)
		}
		if scaled >= 1024 {
			return Float16Bits(sign<<15 | 0x0400)
		}
		return Float16Bits(sign<<15 | uint16(scaled))
	}
	frac, exp := math.Frexp(a)
	e := exp - 1
	mant := math.RoundToEven((2*frac - 1) * 1024)
	if mant == 1024 {
		mant = 0
		e++
	}
	if e > 15 {
		return Float16Bits(sign<<15 | 0x7C00)
	}
	return Float16Bits(sign<<15 | uint16(e+15)<<10 | uint16(mant))
}

// Float16BitsToFloat32 mengonversi bit pattern binary16 ke float32.
func Float16BitsToFloat32(b Float16Bits) float32 {
	bits := uint32(b)
	sign := uint32(bits>>15) & 0x1
	exp := int((bits>>10)&0x1F) - 15
	mant := bits & 0x3FF
	var f uint32
	f |= sign << 31
	switch {
	case exp == 16 && mant != 0:
		f |= 0x7FC00000 // NaN
	case exp == 16 && mant == 0:
		f |= 0x7F800000 // infinity
	case exp == -15 && mant == 0:
		f |= 0
	case exp == -15 && mant != 0:
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3FF
		f |= uint32(exp+127) << 23
		f |= uint32(mant) << 13
	default:
		f |= uint32(exp+127) << 23
		f |= uint32(mant) << 13
	}
	return math.Float32frombits(f)
}

// Float32ToBFloat16Bits mengonversi float32 ke bit pattern bfloat16 dengan
// pembulatan round-to-nearest-even pada 16 bit rendah. Range mengikuti float32;
// NaN tetap NaN dan overflow menjadi +/-Inf.
func Float32ToBFloat16Bits(v float32) BFloat16Bits {
	bits := math.Float32bits(v)
	// NaN dipertahankan sebagai NaN: pembulatan ke bit teratas dapat
	// membawa payload besar melintasi batas exponent menjadi Inf
	// (0x7FFF -> 0x8000) atau meluap keluar 32 bit menjadi nol.
	if bits&0x7F800000 == 0x7F800000 && bits&0x007FFFFF != 0 {
		return BFloat16Bits((bits >> 16) | 0x0040)
	}
	rounded := bits >> 16
	remainder := bits & 0xFFFF
	if remainder > 0x8000 || (remainder == 0x8000 && rounded&1 == 1) {
		rounded++
	}
	return BFloat16Bits(rounded)
}

// BFloat16BitsToFloat32 mengonversi bit pattern bfloat16 ke float32. Pergeseran
// 16 bit eksak untuk normal, subnormal, nol, Inf, dan NaN karena bfloat16
// memakai field eksponen dan mantissa float32 yang dipotong.
func BFloat16BitsToFloat32(b BFloat16Bits) float32 {
	return math.Float32frombits(uint32(b) << 16)
}
