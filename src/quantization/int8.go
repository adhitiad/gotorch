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

// Int8Range adalah rentang representasi int8.
const (
	Int8Min = -128
	Int8Max = 127
)

// QuantizeInt8 mengonversi tensor float32/float64 ke tensor int8 menggunakan
// parameter kuantisasi yang diberikan. q = round(x / scale + zero_point),
// dibatasi ke rentang int8 [-128, 127]. Untuk skema per_channel, axis
// menentukan dimensi yang ditentukan skala/titik-nol masing-masing.
func QuantizeInt8(t *tensor.Tensor, params QuantParams) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := params.Validate(); err != nil {
		return nil, err
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	numel, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, err
		}
		qvalues := make([]int8, numel)
		if err := quantizeFloat32ToInt8(values, params, dims, qvalues); err != nil {
			return nil, err
		}
		out, err := tensor.NewTensor(dtype.Int8, dims...)
		if err != nil {
			return nil, err
		}
		if err := tensor.Write(out, qvalues); err != nil {
			out.Close()
			return nil, err
		}
		return out, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, err
		}
		qvalues := make([]int8, numel)
		if err := quantizeFloat64ToInt8(values, params, dims, qvalues); err != nil {
			return nil, err
		}
		out, err := tensor.NewTensor(dtype.Int8, dims...)
		if err != nil {
			return nil, err
		}
		if err := tensor.Write(out, qvalues); err != nil {
			out.Close()
			return nil, err
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: cannot quantize dtype %s to int8", errs.ErrUnsupportedDType, meta.DType())
	}
}

// DequantizeInt8 mengonversi tensor int8 ke tensor float32 menggunakan
// parameter kuantisasi. x = (q - zero_point) * scale.
func DequantizeInt8(t *tensor.Tensor, params QuantParams) (*tensor.Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := params.Validate(); err != nil {
		return nil, err
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: expected int8 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	dims := meta.Shape().Dims()
	numel, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	values, err := tensor.Read[int8](t)
	if err != nil {
		return nil, err
	}
	fvalues := make([]float32, numel)
	if err := dequantizeInt8ToFloat32(values, params, dims, fvalues); err != nil {
		return nil, err
	}
	out, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, fvalues); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// quantizeFloat32ToInt8 mengonversi slice float32 ke int8 sesuai skema.
func quantizeFloat32ToInt8(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
	switch params.Scheme {
	case SchemePerTensor:
		if len(params.Scales) != 1 || len(params.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point", errs.ErrInvalidArgument)
		}
		scale := params.Scales[0]
		zp := params.ZeroPoints[0]
		for i, v := range values {
			qvalues[i] = quantizeFloat32(float64(v), scale, zp)
		}
	case SchemePerChannel:
		return quantizePerChannelFloat32(values, params, dims, qvalues)
	case SchemePerBlock:
		return quantizePerBlockFloat32(values, params, dims, qvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot quantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// quantizeFloat64ToInt8 mengonversi slice float64 ke int8 sesuai skema.
func quantizeFloat64ToInt8(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
	switch params.Scheme {
	case SchemePerTensor:
		if len(params.Scales) != 1 || len(params.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point", errs.ErrInvalidArgument)
		}
		scale := params.Scales[0]
		zp := params.ZeroPoints[0]
		for i, v := range values {
			qvalues[i] = quantizeFloat64(v, scale, zp)
		}
	case SchemePerChannel:
		return quantizePerChannelFloat64(values, params, dims, qvalues)
	case SchemePerBlock:
		return quantizePerBlockFloat64(values, params, dims, qvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot quantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// saturateRoundToInt64 membulatkan rasio dan menjenuhkan ke rentang
// int64 TANPA konversi float->int di luar rentang (bug-hunt D3):
// int64(1e30) pada arsitektur umum menghasilkan MinInt64, yang
// kemudian "terjepit" clamp ke batas bawah — saturasi berbalik
// tanda. Perbandingan dilakukan dalam float64 sebelum konversi;
// float64(math.MaxInt64) == 2^63 sehingga rasio >= itu dijenuhkan.
func saturateRoundToInt64(ratio float64) int64 {
	r := math.Round(ratio)
	if r >= float64(math.MaxInt64) {
		return math.MaxInt64
	}
	if r <= float64(math.MinInt64) {
		return math.MinInt64
	}
	return int64(r)
}

// saturateQuantize adalah saturateRoundToInt64(v/scale) + zp dengan
// penjumlahan jenuh agar zp positif tidak wrap dari MaxInt64.
func saturateQuantize(v float64, scale float64, zp int64) int64 {
	q := saturateRoundToInt64(v / scale)
	if zp > 0 && q > math.MaxInt64-zp {
		return math.MaxInt64
	}
	if zp < 0 && q < math.MinInt64-zp {
		return math.MinInt64
	}
	return q + zp
}

// quantizeFloat32 mengonversi satu nilai float32 ke int8.
func quantizeFloat32(v float64, scale float64, zp int64) int8 {
	q := saturateQuantize(v, scale, zp)
	if q < Int8Min {
		q = Int8Min
	}
	if q > Int8Max {
		q = Int8Max
	}
	return int8(q)
}

// quantizeFloat64 mengonversi satu nilai float64 ke int8.
func quantizeFloat64(v float64, scale float64, zp int64) int8 {
	q := saturateQuantize(v, scale, zp)
	if q < Int8Min {
		q = Int8Min
	}
	if q > Int8Max {
		q = Int8Max
	}
	return int8(q)
}

// dequantizeInt8ToFloat32 mengonversi slice int8 ke float32 sesuai skema.
func dequantizeInt8ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	switch params.Scheme {
	case SchemePerTensor:
		if len(params.Scales) != 1 || len(params.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point", errs.ErrInvalidArgument)
		}
		scale := params.Scales[0]
		zp := params.ZeroPoints[0]
		for i, q := range qvalues {
			fvalues[i] = float32((float64(q) - float64(zp)) * scale)
		}
	case SchemePerChannel:
		return dequantizePerChannelInt8(qvalues, params, dims, fvalues)
	case SchemePerBlock:
		return dequantizePerBlockInt8(qvalues, params, dims, fvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot dequantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// quantizePerChannelFloat32 mengonversi float32 ke int8 per channel (axis).
func quantizePerChannelFloat32(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
	axis := params.Axis
	if axis < 0 || axis >= int64(len(dims)) {
		return fmt.Errorf("%w: per_channel axis %d out of range for %d dims", errs.ErrInvalidArgument, axis, len(dims))
	}
	numChannels := dims[axis]
	if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
		return fmt.Errorf("%w: per_channel scales/zero points count %d != channels %d", errs.ErrInvalidArgument, len(params.Scales), numChannels)
	}
	// Hitung stride untuk axis: jumlah elemen per slice di luar axis.
	outerSize := int64(1)
	for i := int64(0); i < axis; i++ {
		outerSize *= dims[i]
	}
	innerSize := int64(1)
	for i := axis + 1; i < int64(len(dims)); i++ {
		innerSize *= dims[i]
	}
	channelSize := innerSize

	for c := int64(0); c < numChannels; c++ {
		scale := params.Scales[c]
		zp := params.ZeroPoints[c]
		// Setiap elemen dalam channel c menempati posisi c*channelSize + s
		// dalam setiap blok outer.
		for o := int64(0); o < outerSize; o++ {
			base := (o*numChannels + c) * channelSize
			for i := int64(0); i < channelSize; i++ {
				qvalues[base+i] = quantizeFloat32(float64(values[base+i]), scale, zp)
			}
		}
	}
	return nil
}

// quantizePerChannelFloat64 mengonversi float64 ke int8 per channel (axis).
func quantizePerChannelFloat64(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
	axis := params.Axis
	if axis < 0 || axis >= int64(len(dims)) {
		return fmt.Errorf("%w: per_channel axis %d out of range for %d dims", errs.ErrInvalidArgument, axis, len(dims))
	}
	numChannels := dims[axis]
	if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
		return fmt.Errorf("%w: per_channel scales/zero points count %d != channels %d", errs.ErrInvalidArgument, len(params.Scales), numChannels)
	}
	outerSize := int64(1)
	for i := int64(0); i < axis; i++ {
		outerSize *= dims[i]
	}
	innerSize := int64(1)
	for i := axis + 1; i < int64(len(dims)); i++ {
		innerSize *= dims[i]
	}
	channelSize := innerSize

	for c := int64(0); c < numChannels; c++ {
		scale := params.Scales[c]
		zp := params.ZeroPoints[c]
		for o := int64(0); o < outerSize; o++ {
			base := (o*numChannels + c) * channelSize
			for i := int64(0); i < channelSize; i++ {
				qvalues[base+i] = quantizeFloat64(values[base+i], scale, zp)
			}
		}
	}
	return nil
}

// quantizePerBlockFloat32 mengonversi float32 ke int8 per blok.
func quantizePerBlockFloat32(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := (int64(len(values)) + params.BlockSize - 1) / params.BlockSize
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(values)) {
			end = int64(len(values))
		}
		for i := start; i < end; i++ {
			qvalues[i] = quantizeFloat32(float64(values[i]), scale, zp)
		}
	}
	return nil
}

// quantizePerBlockFloat64 mengonversi float64 ke int8 per blok.
func quantizePerBlockFloat64(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := (int64(len(values)) + params.BlockSize - 1) / params.BlockSize
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(values)) {
			end = int64(len(values))
		}
		for i := start; i < end; i++ {
			qvalues[i] = quantizeFloat64(values[i], scale, zp)
		}
	}
	return nil
}

// dequantizePerChannelInt8 mengonversi int8 ke float32 per channel (axis).
func dequantizePerChannelInt8(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	axis := params.Axis
	if axis < 0 || axis >= int64(len(dims)) {
		return fmt.Errorf("%w: per_channel axis %d out of range for %d dims", errs.ErrInvalidArgument, axis, len(dims))
	}
	numChannels := dims[axis]
	if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
		return fmt.Errorf("%w: per_channel scales/zero points count %d != channels %d", errs.ErrInvalidArgument, len(params.Scales), numChannels)
	}
	outerSize := int64(1)
	for i := int64(0); i < axis; i++ {
		outerSize *= dims[i]
	}
	innerSize := int64(1)
	for i := axis + 1; i < int64(len(dims)); i++ {
		innerSize *= dims[i]
	}
	channelSize := innerSize

	for c := int64(0); c < numChannels; c++ {
		scale := params.Scales[c]
		zp := params.ZeroPoints[c]
		for o := int64(0); o < outerSize; o++ {
			base := (o*numChannels + c) * channelSize
			for i := int64(0); i < channelSize; i++ {
				fvalues[base+i] = float32((float64(qvalues[base+i]) - float64(zp)) * scale)
			}
		}
	}
	return nil
}
