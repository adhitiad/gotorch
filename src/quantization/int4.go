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

// Int4Range adalah rentang representasi int4 bertanda.
const (
	Int4Min = -8
	Int4Max = 7
)

// int4ToUint8Nibble mengonversi nilai int4 [-8, 7] ke unsigned nibble [0, 15].
func int4ToUint8Nibble(v int8) uint8 {
	return uint8(v + 8)
}

// uint8NibbleToInt4 mengonversi unsigned nibble [0, 15] ke nilai int4 [-8, 7].
func uint8NibbleToInt4(n uint8) int8 {
	return int8(n) - 8
}

// packInt4Bytes mem-pasangkan dua nilai int4 ke dalam satu byte uint8.
// high diletakkan di nibble atas, low di nibble bawah.
func packInt4Bytes(high, low int8) uint8 {
	return (int4ToUint8Nibble(high) << 4) | int4ToUint8Nibble(low)
}

// unpackInt4Bytes mengembalikan dua nilai int4 dari satu byte uint8.
func unpackInt4Bytes(b uint8) (high, low int8) {
	high = uint8NibbleToInt4(uint8(b >> 4))
	low = uint8NibbleToInt4(uint8(b & 0x0F))
	return high, low
}

// QuantizeInt4 mengonversi tensor float32/float64 ke tensor uint8 yang
// mem-pack dua nilai int4 per byte (high nibble dan low nibble). Untuk N
// elemen, output memiliki ceil(N/2) byte. q = round(x / scale + zero_point),
// dibatasi ke rentang int4 [-8, 7]. Untuk skema per_channel, axis menentukan
// dimensi yang ditentukan skala/titik-nol masing-masing.
func QuantizeInt4(t *tensor.Tensor, params QuantParams) (*tensor.Tensor, error) {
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
		if err := quantizeFloat32ToInt4(values, params, dims, qvalues); err != nil {
			return nil, err
		}
		return packInt4(qvalues, numel, dims)
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, err
		}
		qvalues := make([]int8, numel)
		if err := quantizeFloat64ToInt4(values, params, dims, qvalues); err != nil {
			return nil, err
		}
		return packInt4(qvalues, numel, dims)
	default:
		return nil, fmt.Errorf("%w: cannot quantize dtype %s to int4", errs.ErrUnsupportedDType, meta.DType())
	}
}

// DequantizeInt4 mengonversi tensor uint8 (packed int4) ke tensor float32
// menggunakan parameter kuantisasi. x = (q - zero_point) * scale.
func DequantizeInt4(t *tensor.Tensor, params QuantParams) (*tensor.Tensor, error) {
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
	if meta.DType() != dtype.Uint8 {
		return nil, fmt.Errorf("%w: expected uint8 packed int4 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	numelBytes, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	// Setiap byte menyimpan 2 nilai int4, jadi jumlah elemen asli = bytes * 2.
	numel := numelBytes * 2
	values, err := tensor.Read[uint8](t)
	if err != nil {
		return nil, err
	}
	if int64(len(values)) != numelBytes {
		return nil, fmt.Errorf("%w: packed int4 byte count %d != tensor numel %d", errs.ErrInvalidState, len(values), numelBytes)
	}
	// Helper dequantisasi per_channel/per_block beroperasi pada jumlah
	// elemen ter-unpack, bukan pada bentuk byte ter-packed: meneruskan
	// dims tensor packed ([bytes]) akan selalu salah hitung saluran/
	// blok terhadap qvalues yang panjangnya dua kali byte. Bentuk asli
	// tidak disimpan packInt4 (1-D bytes), jadi dequantisasi datar
	// [numel] adalah satu-satunya interpretasi yang konsisten.
	dims := []int64{numel}
	qvalues := make([]int8, numel)
	for i, b := range values {
		high, low := unpackInt4Bytes(b)
		qvalues[i*2] = high
		if int64(i*2+1) < numel {
			qvalues[i*2+1] = low
		}
	}
	fvalues := make([]float32, numel)
	if err := dequantizeInt4ToFloat32(qvalues, params, dims, fvalues); err != nil {
		return nil, err
	}
	out, err := tensor.NewTensor(dtype.Float32, numel)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, fvalues); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// packInt4 mem-pack slice int8 ke tensor uint8 dengan 2 nilai per byte.
func packInt4(qvalues []int8, numel int64, dims []int64) (*tensor.Tensor, error) {
	numBytes := (numel + 1) / 2
	packed := make([]uint8, numBytes)
	for i := int64(0); i < numel; i += 2 {
		high := qvalues[i]
		low := int8(0)
		if i+1 < numel {
			low = qvalues[i+1]
		}
		packed[i/2] = packInt4Bytes(high, low)
	}
	out, err := tensor.NewTensor(dtype.Uint8, numBytes)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, packed); err != nil {
		out.Close()
		return nil, err
	}
	// Catat shape asli sebagai metadata? Tensor uint8 1-D hanya menyimpan bytes.
	// Pemanggil harus menyimpan dims terpisah atau mengandalkan konvensi.
	_ = dims
	return out, nil
}

// quantizeFloat32ToInt4 mengonversi slice float32 ke int4 sesuai skema.
func quantizeFloat32ToInt4(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
	switch params.Scheme {
	case SchemePerTensor:
		if len(params.Scales) != 1 || len(params.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point", errs.ErrInvalidArgument)
		}
		scale := params.Scales[0]
		zp := params.ZeroPoints[0]
		for i, v := range values {
			qvalues[i] = quantizeFloat32ToInt4Scalar(float64(v), scale, zp)
		}
	case SchemePerChannel:
		return quantizePerChannelFloat32ToInt4(values, params, dims, qvalues)
	case SchemePerBlock:
		return quantizePerBlockFloat32ToInt4(values, params, dims, qvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot quantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// quantizeFloat64ToInt4 mengonversi slice float64 ke int4 sesuai skema.
func quantizeFloat64ToInt4(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
	switch params.Scheme {
	case SchemePerTensor:
		if len(params.Scales) != 1 || len(params.ZeroPoints) != 1 {
			return fmt.Errorf("%w: per_tensor requires exactly one scale and zero point", errs.ErrInvalidArgument)
		}
		scale := params.Scales[0]
		zp := params.ZeroPoints[0]
		for i, v := range values {
			qvalues[i] = quantizeFloat64ToInt4Scalar(v, scale, zp)
		}
	case SchemePerChannel:
		return quantizePerChannelFloat64ToInt4(values, params, dims, qvalues)
	case SchemePerBlock:
		return quantizePerBlockFloat64ToInt4(values, params, dims, qvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot quantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// quantizeFloat32ToInt4Scalar mengonversi satu nilai float32 ke int4.
func quantizeFloat32ToInt4Scalar(v float64, scale float64, zp int64) int8 {
	q := int64(math.Round(v/scale)) + zp
	if q < Int4Min {
		q = Int4Min
	}
	if q > Int4Max {
		q = Int4Max
	}
	return int8(q)
}

// quantizeFloat64ToInt4Scalar mengonversi satu nilai float64 ke int4.
func quantizeFloat64ToInt4Scalar(v float64, scale float64, zp int64) int8 {
	q := int64(math.Round(v/scale)) + zp
	if q < Int4Min {
		q = Int4Min
	}
	if q > Int4Max {
		q = Int4Max
	}
	return int8(q)
}

// dequantizeInt4ToFloat32 mengonversi slice int4 ke float32 sesuai skema.
func dequantizeInt4ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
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
		return dequantizePerChannelInt4ToFloat32(qvalues, params, dims, fvalues)
	case SchemePerBlock:
		return dequantizePerBlockInt4ToFloat32(qvalues, params, dims, fvalues)
	case SchemeNone:
		return fmt.Errorf("%w: scheme none cannot dequantize", errs.ErrInvalidArgument)
	default:
		return fmt.Errorf("%w: unknown scheme %q", errs.ErrInvalidArgument, params.Scheme)
	}
	return nil
}

// quantizePerChannelFloat32ToInt4 mengonversi float32 ke int4 per channel (axis).
func quantizePerChannelFloat32ToInt4(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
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
				qvalues[base+i] = quantizeFloat32ToInt4Scalar(float64(values[base+i]), scale, zp)
			}
		}
	}
	return nil
}

// quantizePerChannelFloat64ToInt4 mengonversi float64 ke int4 per channel (axis).
func quantizePerChannelFloat64ToInt4(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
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
				qvalues[base+i] = quantizeFloat64ToInt4Scalar(values[base+i], scale, zp)
			}
		}
	}
	return nil
}

// quantizePerBlockFloat32ToInt4 mengonversi float32 ke int4 per blok.
func quantizePerBlockFloat32ToInt4(values []float32, params QuantParams, dims []int64, qvalues []int8) error {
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
			qvalues[i] = quantizeFloat32ToInt4Scalar(float64(values[i]), scale, zp)
		}
	}
	return nil
}

// quantizePerBlockFloat64ToInt4 mengonversi float64 ke int4 per blok.
func quantizePerBlockFloat64ToInt4(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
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
			qvalues[i] = quantizeFloat64ToInt4Scalar(values[i], scale, zp)
		}
	}
	return nil
}

// dequantizePerChannelInt4ToFloat32 mengonversi int4 ke float32 per channel (axis).
func dequantizePerChannelInt4ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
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

// dequantizePerBlockInt4ToFloat32 mengonversi int4 ke float32 per blok.
func dequantizePerBlockInt4ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := (int64(len(qvalues)) + params.BlockSize - 1) / params.BlockSize
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(qvalues)) {
			end = int64(len(qvalues))
		}
		for i := start; i < end; i++ {
			fvalues[i] = float32((float64(qvalues[i]) - float64(zp)) * scale)
		}
	}
	return nil
}
