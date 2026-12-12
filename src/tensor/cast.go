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
	// Integer -> integer dilakukan eksak tanpa perantara float64:
	// lewat float64 membulatkan nilai di atas 2^53 (mis. int64/uint64
	// di dekat 2^63) sebelum saturasi, menghasilkan nilai salah pada
	// cast yang seharusnya eksak atau saturasi murni integer.
	if isIntegerDType(meta.DType()) && isIntegerDType(target) {
		return castIntegerExact(src, meta.DType(), target, meta.Shape().Dims())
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

func isIntegerDType(dt dtype.DType) bool {
	switch dt {
	case dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64:
		return true
	default:
		return false
	}
}

func isUnsignedIntegerDType(dt dtype.DType) bool {
	switch dt {
	case dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64:
		return true
	default:
		return false
	}
}

// castIntegerExact mengonversi antar dtype integer/bool dengan
// saturasi per target, tanpa konversi float perantara.
func castIntegerExact(src *Tensor, srcDType, target dtype.DType, dims []int64) (*Tensor, error) {
	dst, err := NewTensor(target, dims...)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*Tensor, error) {
		_ = dst.Close()
		return nil, err
	}
	if isUnsignedIntegerDType(srcDType) {
		// Sumber unsigned dibaca sebagai uint64 penuh.
		values, err := readAsUint64(src, srcDType)
		if err != nil {
			return fail(err)
		}
		switch target {
		case dtype.Bool:
			out := make([]bool, len(values))
			for i, v := range values {
				out[i] = v != 0
			}
			return dst, Write(dst, out)
		case dtype.Int8:
			return dst, Write(dst, saturateUintToInt8(values))
		case dtype.Int16:
			return dst, Write(dst, saturateUintToInt16(values))
		case dtype.Int32:
			return dst, Write(dst, saturateUintToInt32(values))
		case dtype.Int64:
			return dst, Write(dst, saturateUintToInt64(values))
		case dtype.Uint8:
			return dst, Write(dst, saturateUintToUint8(values))
		case dtype.Uint16:
			return dst, Write(dst, saturateUintToUint16(values))
		case dtype.Uint32:
			return dst, Write(dst, saturateUintToUint32(values))
		case dtype.Uint64:
			return dst, Write(dst, values)
		}
		return fail(fmt.Errorf("%w: cast to %s is not supported", errs.ErrUnsupportedDType, target))
	}
	// Sumber signed/bool dibaca sebagai int64 penuh.
	values, err := readAsInt64(src, srcDType)
	if err != nil {
		return fail(err)
	}
	switch target {
	case dtype.Bool:
		out := make([]bool, len(values))
		for i, v := range values {
			out[i] = v != 0
		}
		return dst, Write(dst, out)
	case dtype.Int8:
		return dst, Write(dst, saturateIntToInt8(values))
	case dtype.Int16:
		return dst, Write(dst, saturateIntToInt16(values))
	case dtype.Int32:
		return dst, Write(dst, saturateIntToInt32(values))
	case dtype.Int64:
		return dst, Write(dst, values)
	case dtype.Uint8:
		return dst, Write(dst, saturateIntToUint8(values))
	case dtype.Uint16:
		return dst, Write(dst, saturateIntToUint16(values))
	case dtype.Uint32:
		return dst, Write(dst, saturateIntToUint32(values))
	case dtype.Uint64:
		return dst, Write(dst, saturateIntToUint64(values))
	}
	return fail(fmt.Errorf("%w: cast to %s is not supported", errs.ErrUnsupportedDType, target))
}

func readAsInt64(src *Tensor, dt dtype.DType) ([]int64, error) {
	switch dt {
	case dtype.Bool:
		v, err := Read[bool](src)
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(v))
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
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out, nil
	case dtype.Int16:
		v, err := Read[int16](src)
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out, nil
	case dtype.Int32:
		v, err := Read[int32](src)
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out, nil
	case dtype.Int64:
		return Read[int64](src)
	default:
		return nil, fmt.Errorf("%w: cast from %s is not supported", errs.ErrUnsupportedDType, dt)
	}
}

func readAsUint64(src *Tensor, dt dtype.DType) ([]uint64, error) {
	switch dt {
	case dtype.Uint8:
		v, err := Read[uint8](src)
		if err != nil {
			return nil, err
		}
		out := make([]uint64, len(v))
		for i, x := range v {
			out[i] = uint64(x)
		}
		return out, nil
	case dtype.Uint16:
		v, err := Read[uint16](src)
		if err != nil {
			return nil, err
		}
		out := make([]uint64, len(v))
		for i, x := range v {
			out[i] = uint64(x)
		}
		return out, nil
	case dtype.Uint32:
		v, err := Read[uint32](src)
		if err != nil {
			return nil, err
		}
		out := make([]uint64, len(v))
		for i, x := range v {
			out[i] = uint64(x)
		}
		return out, nil
	case dtype.Uint64:
		return Read[uint64](src)
	default:
		return nil, fmt.Errorf("%w: cast from %s is not supported", errs.ErrUnsupportedDType, dt)
	}
}

func clampInt64(v, lo, hi int64) int64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func saturateIntToInt8(v []int64) []int8 {
	out := make([]int8, len(v))
	for i, x := range v {
		out[i] = int8(clampInt64(x, math.MinInt8, math.MaxInt8))
	}
	return out
}

func saturateIntToInt16(v []int64) []int16 {
	out := make([]int16, len(v))
	for i, x := range v {
		out[i] = int16(clampInt64(x, math.MinInt16, math.MaxInt16))
	}
	return out
}

func saturateIntToInt32(v []int64) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		out[i] = int32(clampInt64(x, math.MinInt32, math.MaxInt32))
	}
	return out
}

func saturateIntToUint8(v []int64) []uint8 {
	out := make([]uint8, len(v))
	for i, x := range v {
		out[i] = uint8(clampInt64(x, 0, math.MaxUint8))
	}
	return out
}

func saturateIntToUint16(v []int64) []uint16 {
	out := make([]uint16, len(v))
	for i, x := range v {
		out[i] = uint16(clampInt64(x, 0, math.MaxUint16))
	}
	return out
}

func saturateIntToUint32(v []int64) []uint32 {
	out := make([]uint32, len(v))
	for i, x := range v {
		out[i] = uint32(clampInt64(x, 0, math.MaxUint32))
	}
	return out
}

func saturateIntToUint64(v []int64) []uint64 {
	out := make([]uint64, len(v))
	for i, x := range v {
		if x < 0 {
			out[i] = 0
		} else {
			out[i] = uint64(x)
		}
	}
	return out
}

func saturateUintToInt8(v []uint64) []int8 {
	out := make([]int8, len(v))
	for i, x := range v {
		if x > math.MaxInt8 {
			out[i] = math.MaxInt8
		} else {
			out[i] = int8(x)
		}
	}
	return out
}

func saturateUintToInt16(v []uint64) []int16 {
	out := make([]int16, len(v))
	for i, x := range v {
		if x > math.MaxInt16 {
			out[i] = math.MaxInt16
		} else {
			out[i] = int16(x)
		}
	}
	return out
}

func saturateUintToInt32(v []uint64) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		if x > math.MaxInt32 {
			out[i] = math.MaxInt32
		} else {
			out[i] = int32(x)
		}
	}
	return out
}

func saturateUintToInt64(v []uint64) []int64 {
	out := make([]int64, len(v))
	for i, x := range v {
		if x > math.MaxInt64 {
			out[i] = math.MaxInt64
		} else {
			out[i] = int64(x)
		}
	}
	return out
}

func saturateUintToUint8(v []uint64) []uint8 {
	out := make([]uint8, len(v))
	for i, x := range v {
		if x > math.MaxUint8 {
			out[i] = math.MaxUint8
		} else {
			out[i] = uint8(x)
		}
	}
	return out
}

func saturateUintToUint16(v []uint64) []uint16 {
	out := make([]uint16, len(v))
	for i, x := range v {
		if x > math.MaxUint16 {
			out[i] = math.MaxUint16
		} else {
			out[i] = uint16(x)
		}
	}
	return out
}

func saturateUintToUint32(v []uint64) []uint32 {
	out := make([]uint32, len(v))
	for i, x := range v {
		if x > math.MaxUint32 {
			out[i] = math.MaxUint32
		} else {
			out[i] = uint32(x)
		}
	}
	return out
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
			// Langsung dari float64: lewat float32 adalah double
			// rounding yang dapat salah 1 ulp pada kasus halfway.
			v[i] = Float64ToFloat16Bits(x)
		}
		return Write(dst, v)
	case dtype.BFloat16:
		v := make([]BFloat16Bits, len(values))
		for i, x := range values {
			v[i] = Float64ToBFloat16Bits(x)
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
	return Float64ToFloat16Bits(float64(v))
}

// Float64ToFloat16Bits mengonversi float64 langsung ke bit pattern IEEE 754
// binary16 dengan satu kali pembulatan round-to-nearest-even dari presisi
// sumber. (Konversi lewat float32 adalah double rounding: nilai sedikit di
// atas halfway binary16 dapat terbulat turun ke halfway persis di float32
// lalu ties-to-even ke arah yang salah, berbeda 1 ulp.)
func Float64ToFloat16Bits(v float64) Float16Bits {
	negative := math.Signbit(v)
	a := math.Abs(v)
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

// Float64ToBFloat16Bits mengonversi float64 langsung ke bit pattern
// bfloat16 dengan satu kali round-to-nearest-even dari presisi sumber.
// (Bfloat16 berbagi layout float32 — exponent 8 bit bias 127 — bukan
// float64, sehingga memotong bit float64 tidak menghasilkan pattern
// yang benar; konversi dilakukan secara aritmetika seperti jalur
// Float16.) NaN tetap NaN; overflow menjadi +/-Inf.
func Float64ToBFloat16Bits(v float64) BFloat16Bits {
	negative := math.Signbit(v)
	a := math.Abs(v)
	sign := uint16(0)
	if negative {
		sign = 1
	}
	if math.IsNaN(a) {
		return BFloat16Bits(sign<<15 | 0x7FC0)
	}
	if a == 0 {
		return BFloat16Bits(sign << 15)
	}
	if math.IsInf(a, 0) {
		return BFloat16Bits(sign<<15 | 0x7F80)
	}
	if a < 0x1p-126 {
		// Subnormal bfloat16: kelipatan 2^-133.
		scaled := math.RoundToEven(a * 0x1p133)
		if scaled == 0 {
			return BFloat16Bits(sign << 15)
		}
		if scaled >= 128 {
			return BFloat16Bits(sign<<15 | 0x0080)
		}
		return BFloat16Bits(sign<<15 | uint16(scaled))
	}
	frac, exp := math.Frexp(a)
	e := exp - 1
	mant := math.RoundToEven((2*frac - 1) * 128)
	if mant == 128 {
		mant = 0
		e++
	}
	if e > 127 {
		return BFloat16Bits(sign<<15 | 0x7F80)
	}
	return BFloat16Bits(sign<<15 | uint16(e+127)<<7 | uint16(mant))
}

// BFloat16BitsToFloat32 mengonversi bit pattern bfloat16 ke float32. Pergeseran
// 16 bit eksak untuk normal, subnormal, nol, Inf, dan NaN karena bfloat16
// memakai field eksponen dan mantissa float32 yang dipotong.
func BFloat16BitsToFloat32(b BFloat16Bits) float32 {
	return math.Float32frombits(uint32(b) << 16)
}
