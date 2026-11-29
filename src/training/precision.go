// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PrecisionDtype mengidentifikasi dtype yang digunakan untuk satu aspek
// komputasi mixed-precision.
type PrecisionDtype = dtype.DType

// PrecisionPolicy mengatur kebijakan presisi untuk pelatihan mixed-precision.
// Parameter disimpan di ParamDtype, sementara komputasi forward/backward
// dilakukan di ComputeDtype. Jika kedua-duanya sama, tidak ada casting yang
// terjadi. Kebijakan ini difungsikan sebagai hook: trainer dan model
// memanggil CastParameter/CastCompute untuk mengonversi tensor sesuai kebijakan.
type PrecisionPolicy struct {
	// ParamDtype adalah dtype untuk penyimpanan parameter model. Default
	// Float32. Float16/BFloat16 menghemat memori tetapi memiliki rentang
	// dan presisi yang lebih kecil.
	ParamDtype PrecisionDtype
	// ComputeDtype adalah dtype untuk komputasi forward/backward. Default
	// Float32. Float16/BFloat16 mempercepat komputasi di hardware yang
	// mendukungnya tetapi dapat menyebabkan underflow/overflow gradien.
	ComputeDtype PrecisionDtype
	// LossScale adalah skalar yang dikalikan ke loss sebelum backward untuk
	// mencegah underflow gradien di presisi rendah. 1 berarti tidak ada
	// scaling. Biasanya dipakai dengan Float16 compute.
	LossScale float64
}

// DefaultPrecisionPolicy mengembalikan kebijakan default (semua Float32,
// tanpa scaling).
func DefaultPrecisionPolicy() PrecisionPolicy {
	return PrecisionPolicy{
		ParamDtype:   dtype.Float32,
		ComputeDtype: dtype.Float32,
		LossScale:    1.0,
	}
}

// Validate memastikan kebijakan valid.
func (p PrecisionPolicy) Validate() error {
	for _, d := range []PrecisionDtype{p.ParamDtype, p.ComputeDtype} {
		switch d {
		case dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
			// valid
		default:
			return fmt.Errorf("%w: unsupported precision dtype %s", errs.ErrUnsupportedDType, d)
		}
	}
	if p.LossScale <= 0 {
		return fmt.Errorf("%w: loss scale must be positive, got %g", errs.ErrInvalidArgument, p.LossScale)
	}
	return nil
}

// CastParameter mengonversi tensor parameter ke ParamDtype. Jika tensor
// sudah memiliki dtype yang sama, tensor dikembalikan tanpa salinan (pemanggil
// tetap bertanggung jawab atas lifecycle miliknya).
func (p PrecisionPolicy) CastParameter(value *tensor.Tensor) (*tensor.Tensor, error) {
	if value == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	meta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() == p.ParamDtype {
		return value, nil
	}
	return castTensor(value, p.ParamDtype)
}

// CastCompute mengonversi tensor komputasi ke ComputeDtype. Semantik sama
// dengan CastParameter.
func (p PrecisionPolicy) CastCompute(value *tensor.Tensor) (*tensor.Tensor, error) {
	if value == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	meta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() == p.ComputeDtype {
		return value, nil
	}
	return castTensor(value, p.ComputeDtype)
}

// castTensor mengonversi tensor dari satu dtype ke dtype lain dengan
// membaca ulang nilai float64 dan menulis ulang.
func castTensor(value *tensor.Tensor, dst dtype.DType) (*tensor.Tensor, error) {
	meta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	values, err := readFloatValuesGeneric(value)
	if err != nil {
		return nil, err
	}
	metaDims := meta.Shape().Dims()
	dstTensor, err := tensor.NewTensor(dst, metaDims...)
	if err != nil {
		return nil, err
	}
	switch dst {
	case dtype.Float32:
		f32 := make([]float32, len(values))
		for i, v := range values {
			f32[i] = float32(v)
		}
		if err := tensor.Write(dstTensor, f32); err != nil {
			dstTensor.Close()
			return nil, err
		}
	case dtype.Float64:
		if err := tensor.Write(dstTensor, values); err != nil {
			dstTensor.Close()
			return nil, err
		}
	case dtype.Float16:
		bits := make([]tensor.Float16Bits, len(values))
		for i, v := range values {
			bits[i] = float32ToFloat16Bits(float32(v))
		}
		if err := tensor.Write(dstTensor, bits); err != nil {
			dstTensor.Close()
			return nil, err
		}
	case dtype.BFloat16:
		bits := make([]tensor.BFloat16Bits, len(values))
		for i, v := range values {
			bits[i] = float32ToBFloat16Bits(float32(v))
		}
		if err := tensor.Write(dstTensor, bits); err != nil {
			dstTensor.Close()
			return nil, err
		}
	default:
		dstTensor.Close()
		return nil, fmt.Errorf("%w: unsupported cast target %s", errs.ErrUnsupportedDType, dst)
	}
	return dstTensor, nil
}

// readFloatValuesGeneric membaca semua nilai tensor sebagai []float64.
func readFloatValuesGeneric(value *tensor.Tensor) ([]float64, error) {
	meta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(item)
		}
		return result, nil
	case dtype.Float64:
		return tensor.Read[float64](value)
	case dtype.Float16:
		items, err := tensor.Read[tensor.Float16Bits](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(float16BitsToFloat32(item))
		}
		return result, nil
	case dtype.BFloat16:
		items, err := tensor.Read[tensor.BFloat16Bits](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(bfloat16BitsToFloat32(item))
		}
		return result, nil
	default:
		return nil, fmt.Errorf("%w: cannot read dtype %s as float", errs.ErrUnsupportedDType, meta.DType())
	}
}

// float32ToFloat16Bits mengonversi float32 ke bit pattern Float16.
func float32ToFloat16Bits(v float32) tensor.Float16Bits {
	// IEEE 754 binary16: 1 sign bit, 5 exponent bits, 10 mantissa bits.
	bits := float32Bits(v)
	sign := uint16(bits>>31) & 0x1
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x007FFFFF

	var h uint16
	h |= sign << 15

	switch {
	case exp > 15:
		h |= 0x7C00 // infinity
	case exp < -14:
		h |= 0 // zero / denormal (diset pendek)
	case exp == -14:
		h |= uint16(mant >> 13) // denormal
	default:
		h |= uint16(exp+15) << 10
		h |= uint16(mant >> 13)
	}
	return tensor.Float16Bits(h)
}

// float16BitsToFloat32 mengonversi bit pattern Float16 ke float32.
func float16BitsToFloat32(b tensor.Float16Bits) float32 {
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
		// denormal
		f |= uint32(mant) << 13
	default:
		f |= uint32(exp+127) << 23
		f |= uint32(mant) << 13
	}
	return float32FromBits(f)
}

// float32ToBFloat16Bits mengonversi float32 ke bit pattern BFloat16.
func float32ToBFloat16Bits(v float32) tensor.BFloat16Bits {
	bits := float32Bits(v)
	sign := uint16(bits>>31) & 0x1
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x007FFFFF

	var h uint16
	h |= sign << 15

	switch {
	case exp > 127:
		h |= 0x7C00 // infinity
	case exp < -126:
		h |= 0 // zero / denormal
	default:
		h |= uint16(exp+127) << 7
		h |= uint16(mant >> 16)
	}
	return tensor.BFloat16Bits(h)
}

// bfloat16BitsToFloat32 mengonversi bit pattern BFloat16 ke float32.
func bfloat16BitsToFloat32(b tensor.BFloat16Bits) float32 {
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
	return float32FromBits(f)
}

// float32Bits mengembalikan bit pattern IEEE 754 float32.
func float32Bits(v float32) uint32 {
	return math.Float32bits(v)
}

// float32FromBits mengembalikan float32 dari bit pattern.
func float32FromBits(b uint32) float32 {
	return math.Float32frombits(b)
}
