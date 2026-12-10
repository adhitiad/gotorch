// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// roundFP16Mantissa menggabungkan field eksponen FP16 dengan mantissa
// float32 23-bit yang dipotong ke 10 bit dengan round-to-nearest-even.
// Kenaikan akibat pembulatan dapat membawa ke field eksponen
// (termasuk ke Inf 0x7C00), persis seperti referensi tensor.
func roundFP16Mantissa(expField uint16, mant uint32) uint16 {
	kept := mant >> 13
	discarded := mant & 0x1FFF
	if discarded > 0x1000 || (discarded == 0x1000 && kept&1 == 1) {
		return expField + uint16(kept) + 1
	}
	return expField + uint16(kept)
}

// Float32ToFloat16 mengonversi float32 ke bit pattern Float16 (IEEE 754
// binary16: 1 sign bit, 5 exponent bits, 10 mantissa bits, bias 15).
func Float32ToFloat16(v float32) tensor.Float16Bits {
	bits := math.Float32bits(v)
	sign := uint16(bits>>31) & 0x1
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x007FFFFF

	var h uint16
	h |= sign << 15

	switch {
	case exp == 128 && mant != 0:
		// NaN dipertahankan sebagai quiet NaN, bukan infinity.
		h |= 0x7E00
	case exp > 15:
		// Overflow ke infinity.
		h |= 0x7C00
	case exp < -14:
		// Subnormal dengan round-to-nearest-even (sama seperti referensi
		// tensor.Float32ToFloat16Bits), bukan flush ke nol: nilai di
		// bawah 2^-14 masih terwakili sebagai subnormal hingga 2^-24.
		m := uint32(mant) | 0x800000
		shift := uint(13 + (-14 - exp))
		if shift < 32 {
			kept := m >> shift
			discarded := m & ((uint32(1) << shift) - 1)
			halfway := uint32(1) << (shift - 1)
			if discarded > halfway || (discarded == halfway && kept&1 == 1) {
				kept++
			}
			// kept dapat menjadi 0x400 (normal terkecil) setelah
			// pembulatan; bit-pattern-nya otomatis benar.
			h |= uint16(kept)
		}
	case exp == -14:
		// Binade normal terkecil: field eksponen = 1, mantissa
		// dibulatkan round-to-nearest-even (bukan truncasi).
		h |= roundFP16Mantissa(uint16(1)<<10, mant)
	default:
		h |= roundFP16Mantissa(uint16(exp+15)<<10, mant)
	}
	return tensor.Float16Bits(h)
}

// Float16ToFloat32 mengonversi bit pattern Float16 ke float32.
func Float16ToFloat32(b tensor.Float16Bits) float32 {
	bits := uint32(b)
	sign := uint32(bits>>15) & 0x1
	exp := int((bits>>10)&0x1F) - 15
	mant := bits & 0x3FF

	var f uint32
	f |= sign << 31

	switch {
	case exp == 16 && mant != 0:
		f |= 0x7FFFFFFF // NaN
	case exp == 16 && mant == 0:
		f |= 0x7F800000 // infinity
	case exp == -15 && mant == 0:
		f |= 0 // zero
	case exp == -15 && mant != 0:
		// Subnormal: normalisasi mantissa ke [1,2) dengan eksponen
		// menyesuaikan (nilai = mant * 2^-24), sama seperti dekoder
		// referensi di tensor.Float16BitsToFloat32.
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

// Float32ToBFloat16 mengonversi float32 ke bit pattern BFloat16 (1 sign bit,
// 8 exponent bits, 7 mantissa bits, bias 127) dengan round-to-nearest-even
// pada 16 bit rendah, sama seperti referensi tensor.Float32ToBFloat16Bits.
// Sebelumnya mantissa dipotong (truncation) sehingga nilai seperti 65504
// dan MaxFloat32 terbuang ke bawah secara sistematis.
func Float32ToBFloat16(v float32) tensor.BFloat16Bits {
	bits := math.Float32bits(v)
	if bits&0x7F800000 == 0x7F800000 && bits&0x007FFFFF != 0 {
		// NaN dipertahankan sebagai quiet NaN (dengan bit tanda asli).
		return tensor.BFloat16Bits(uint16(bits>>16) | 0x0040)
	}
	rounded := bits >> 16
	remainder := bits & 0xFFFF
	if remainder > 0x8000 || (remainder == 0x8000 && rounded&1 == 1) {
		rounded++
	}
	return tensor.BFloat16Bits(rounded)
}

// BFloat16ToFloat32 mengonversi bit pattern BFloat16 ke float32.
func BFloat16ToFloat32(b tensor.BFloat16Bits) float32 {
	bits := uint32(b)
	sign := uint32(bits>>15) & 0x1
	exp := int((bits>>7)&0xFF) - 127
	mant := bits & 0x7F

	var f uint32
	f |= sign << 31

	switch {
	case exp == 255:
		if mant != 0 {
			f |= 0x7FFFFFFF // NaN
		} else {
			f |= 0x7F800000 // infinity
		}
	case exp == -127 && mant == 0:
		f |= 0 // zero
	case exp == -127 && mant != 0:
		f |= uint32(mant) << 16 // denormal
	default:
		f |= uint32(exp+127) << 23
		f |= uint32(mant) << 16
	}
	return math.Float32frombits(f)
}

// Float64ToFloat16 mengonversi float64 ke bit pattern Float16.
func Float64ToFloat16(v float64) tensor.Float16Bits {
	return Float32ToFloat16(float32(v))
}

// Float16ToFloat64 mengonversi bit pattern Float16 ke float64.
func Float16ToFloat64(b tensor.Float16Bits) float64 {
	return float64(Float16ToFloat32(b))
}

// Float64ToBFloat16 mengonversi float64 ke bit pattern BFloat16.
func Float64ToBFloat16(v float64) tensor.BFloat16Bits {
	return Float32ToBFloat16(float32(v))
}

// BFloat16ToFloat64 mengonversi bit pattern BFloat16 ke float64.
func BFloat16ToFloat64(b tensor.BFloat16Bits) float64 {
	return float64(BFloat16ToFloat32(b))
}

// convertTensorToFloat16FromFloat32 mengonversi tensor float32 ke float16.
func convertTensorToFloat16FromFloat32(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[float32](t)
	if err != nil {
		return nil, err
	}
	bits := make([]tensor.Float16Bits, len(values))
	for i, v := range values {
		bits[i] = Float32ToFloat16(v)
	}
	out, err := tensor.NewTensor(dtype.Float16, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, bits); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// convertTensorToFloat16FromFloat64 mengonversi tensor float64 ke float16.
func convertTensorToFloat16FromFloat64(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[float64](t)
	if err != nil {
		return nil, err
	}
	bits := make([]tensor.Float16Bits, len(values))
	for i, v := range values {
		bits[i] = Float64ToFloat16(v)
	}
	out, err := tensor.NewTensor(dtype.Float16, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, bits); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// ConvertTensorToFloat16 mengonversi tensor float32/float64 ke tensor
// dtype.Float16.
func ConvertTensorToFloat16(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float32:
		return convertTensorToFloat16FromFloat32(t, dims)
	case dtype.Float64:
		return convertTensorToFloat16FromFloat64(t, dims)
	default:
		return nil, fmt.Errorf("%w: cannot convert dtype %s to float16", errs.ErrUnsupportedDType, meta.DType())
	}
}

// convertTensorToBFloat16FromFloat32 mengonversi tensor float32 ke bfloat16.
func convertTensorToBFloat16FromFloat32(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[float32](t)
	if err != nil {
		return nil, err
	}
	bits := make([]tensor.BFloat16Bits, len(values))
	for i, v := range values {
		bits[i] = Float32ToBFloat16(v)
	}
	out, err := tensor.NewTensor(dtype.BFloat16, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, bits); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// convertTensorToBFloat16FromFloat64 mengonversi tensor float64 ke bfloat16.
func convertTensorToBFloat16FromFloat64(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[float64](t)
	if err != nil {
		return nil, err
	}
	bits := make([]tensor.BFloat16Bits, len(values))
	for i, v := range values {
		bits[i] = Float64ToBFloat16(v)
	}
	out, err := tensor.NewTensor(dtype.BFloat16, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, bits); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// ConvertTensorToBFloat16 mengonversi tensor float32/float64 ke tensor
// dtype.BFloat16.
func ConvertTensorToBFloat16(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float32:
		return convertTensorToBFloat16FromFloat32(t, dims)
	case dtype.Float64:
		return convertTensorToBFloat16FromFloat64(t, dims)
	default:
		return nil, fmt.Errorf("%w: cannot convert dtype %s to bfloat16", errs.ErrUnsupportedDType, meta.DType())
	}
}

// convertTensorToFloat32FromFloat16 mengonversi tensor float16 ke float32.
func convertTensorToFloat32FromFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.Float16Bits](t)
	if err != nil {
		return nil, err
	}
	f32 := make([]float32, len(values))
	for i, v := range values {
		f32[i] = Float16ToFloat32(v)
	}
	out, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f32); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// convertTensorToFloat32FromBFloat16 mengonversi tensor bfloat16 ke float32.
func convertTensorToFloat32FromBFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.BFloat16Bits](t)
	if err != nil {
		return nil, err
	}
	f32 := make([]float32, len(values))
	for i, v := range values {
		f32[i] = BFloat16ToFloat32(v)
	}
	out, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f32); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// ConvertTensorToFloat32 mengonversi tensor float16/bfloat16 ke tensor
// dtype.Float32.
func ConvertTensorToFloat32(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float16:
		return convertTensorToFloat32FromFloat16(t, dims)
	case dtype.BFloat16:
		return convertTensorToFloat32FromBFloat16(t, dims)
	default:
		return nil, fmt.Errorf("%w: cannot convert dtype %s to float32", errs.ErrUnsupportedDType, meta.DType())
	}
}

// convertTensorToFloat64FromFloat16 mengonversi tensor float16 ke float64.
func convertTensorToFloat64FromFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.Float16Bits](t)
	if err != nil {
		return nil, err
	}
	f64 := make([]float64, len(values))
	for i, v := range values {
		f64[i] = Float16ToFloat64(v)
	}
	out, err := tensor.NewTensor(dtype.Float64, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f64); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// convertTensorToFloat64FromBFloat16 mengonversi tensor bfloat16 ke float64.
func convertTensorToFloat64FromBFloat16(t *tensor.Tensor, dims []int64) (*tensor.Tensor, error) {
	values, err := tensor.Read[tensor.BFloat16Bits](t)
	if err != nil {
		return nil, err
	}
	f64 := make([]float64, len(values))
	for i, v := range values {
		f64[i] = BFloat16ToFloat64(v)
	}
	out, err := tensor.NewTensor(dtype.Float64, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, f64); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// ConvertTensorToFloat64 mengonversi tensor float16/bfloat16 ke tensor
// dtype.Float64.
func ConvertTensorToFloat64(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float16:
		return convertTensorToFloat64FromFloat16(t, dims)
	case dtype.BFloat16:
		return convertTensorToFloat64FromBFloat16(t, dims)
	default:
		return nil, fmt.Errorf("%w: cannot convert dtype %s to float64", errs.ErrUnsupportedDType, meta.DType())
	}
}
