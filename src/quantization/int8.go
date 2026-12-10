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

// quantizeFloat32 mengonversi satu nilai float32 ke int8.
func quantizeFloat32(v float64, scale float64, zp int64) int8 {
	q := int64(math.Round(v/scale)) + zp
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
	q := int64(math.Round(v/scale)) + zp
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

// dequantizePerBlockInt8 mengonversi int8 ke float32 per blok.
func dequantizePerBlockInt8(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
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

// BlockWeightQuantParams menyimpan metadata kuantisasi blockwise untuk matriks
// bobot 2D (M x N). Matriks dibagi menjadi blok-blok seukuran blockM x blockN,
// dan setiap blok memiliki skala serta titik-nol sendiri. Ini adalah pola
// umum untuk weight quantization di model bahasa besar (misalnya GGUF-style
// blockwise quantization).
type BlockWeightQuantParams struct {
	// BlockM adalah ukuran blok pada dimensi baris (M).
	BlockM int64
	// BlockN adalah ukuran blok pada dimensi kolom (N).
	BlockN int64
	// Scales berisi skala per block, jumlahnya = numBlocksM * numBlocksN.
	Scales []float64
	// ZeroPoints berisi titik-nol per block, selaras dengan Scales.
	ZeroPoints []int64
}

// NumBlocksM mengembalikan jumlah block pada dimensi baris untuk matriks M x N.
func (p BlockWeightQuantParams) NumBlocksM(m int64) int64 {
	if p.BlockM <= 0 || m <= 0 {
		return 0
	}
	return (m-1)/p.BlockM + 1
}

// NumBlocksN mengembalikan jumlah block pada dimensi kolom untuk matriks M x N.
func (p BlockWeightQuantParams) NumBlocksN(n int64) int64 {
	if p.BlockN <= 0 || n <= 0 {
		return 0
	}
	return (n-1)/p.BlockN + 1
}

// TotalBlocks mengembalikan total jumlah block untuk matriks M x N.
// Produk yang overflow dijenuhkan ke math.MaxInt64 agar tidak pernah
// sama dengan len(Scales) yang valid dan Validate menolaknya.
func (p BlockWeightQuantParams) TotalBlocks(m, n int64) int64 {
	a := p.NumBlocksM(m)
	b := p.NumBlocksN(n)
	if a > 0 && b > math.MaxInt64/a {
		return math.MaxInt64
	}
	return a * b
}

// Validate memastikan parameter blockwise weight valid.
func (p BlockWeightQuantParams) Validate(m, n int64) error {
	if p.BlockM <= 0 {
		return fmt.Errorf("%w: blockM must be positive, got %d", errs.ErrInvalidArgument, p.BlockM)
	}
	if p.BlockN <= 0 {
		return fmt.Errorf("%w: blockN must be positive, got %d", errs.ErrInvalidArgument, p.BlockN)
	}
	total := p.TotalBlocks(m, n)
	if int64(len(p.Scales)) != total || int64(len(p.ZeroPoints)) != total {
		return fmt.Errorf("%w: blockwise weight requires %d scales and zero points, got %d and %d",
			errs.ErrInvalidArgument, total, len(p.Scales), len(p.ZeroPoints))
	}
	for _, scale := range p.Scales {
		if !(scale > 0) || math.IsInf(scale, 1) {
			return fmt.Errorf("%w: blockwise scale must be positive and finite, got %g", errs.ErrInvalidArgument, scale)
		}
	}
	return nil
}

// QuantizeWeightBlockwise mengonversi matriks float32 M x N ke tensor int8
// dengan kuantisasi blockwise. Setiap block seukuran blockM x blockN
// dikuantisasi dengan skala dan titik-nolnya sendiri. Output adalah tensor
// int8 dengan bentuk [M, N]. Metadata blockwise disimpan secara terpisah
// (bukan dalam tensor) karena tensor hanya menyimpan nilai int8.
func QuantizeWeightBlockwise(matrix []float32, m, n int64, params BlockWeightQuantParams) (*tensor.Tensor, error) {
	if matrix == nil {
		return nil, errs.ErrInvalidArgument
	}
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("%w: matrix dimensions must be positive, got %d x %d", errs.ErrInvalidArgument, m, n)
	}
	if m > 0 && n > math.MaxInt64/m {
		return nil, errs.ErrShapeOverflow
	}
	if int64(len(matrix)) != m*n {
		return nil, fmt.Errorf("%w: matrix length %d != m*n (%d)", errs.ErrInvalidArgument, len(matrix), m*n)
	}
	if err := params.Validate(m, n); err != nil {
		return nil, err
	}

	numBlocksM := params.NumBlocksM(m)
	numBlocksN := params.NumBlocksN(n)

	qvalues := make([]int8, m*n)
	for br := int64(0); br < numBlocksM; br++ {
		rowStart := br * params.BlockM
		rowEnd := rowStart + params.BlockM
		if rowEnd > m {
			rowEnd = m
		}
		for bc := int64(0); bc < numBlocksN; bc++ {
			colStart := bc * params.BlockN
			colEnd := colStart + params.BlockN
			if colEnd > n {
				colEnd = n
			}
			blockIdx := br*numBlocksN + bc
			scale := params.Scales[blockIdx]
			zp := params.ZeroPoints[blockIdx]
			for r := rowStart; r < rowEnd; r++ {
				for c := colStart; c < colEnd; c++ {
					q := int64(math.Round(float64(matrix[r*n+c])/scale)) + zp
					if q < Int8Min {
						q = Int8Min
					}
					if q > Int8Max {
						q = Int8Max
					}
					qvalues[r*n+c] = int8(q)
				}
			}
		}
	}

	out, err := tensor.NewTensor(dtype.Int8, m, n)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, qvalues); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// DequantizeWeightBlockwise mengonversi tensor int8 M x N kembali ke float32
// menggunakan parameter blockwise weight.
func DequantizeWeightBlockwise(q *tensor.Tensor, m, n int64, params BlockWeightQuantParams) ([]float32, error) {
	if q == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := params.Validate(m, n); err != nil {
		return nil, err
	}
	meta, err := q.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: expected int8 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	qvalues, err := tensor.Read[int8](q)
	if err != nil {
		return nil, err
	}
	if int64(len(qvalues)) != m*n {
		return nil, fmt.Errorf("%w: tensor length %d != m*n (%d)", errs.ErrInvalidArgument, len(qvalues), m*n)
	}

	numBlocksM := params.NumBlocksM(m)
	numBlocksN := params.NumBlocksN(n)

	fvalues := make([]float32, m*n)
	for br := int64(0); br < numBlocksM; br++ {
		rowStart := br * params.BlockM
		rowEnd := rowStart + params.BlockM
		if rowEnd > m {
			rowEnd = m
		}
		for bc := int64(0); bc < numBlocksN; bc++ {
			colStart := bc * params.BlockN
			colEnd := colStart + params.BlockN
			if colEnd > n {
				colEnd = n
			}
			blockIdx := br*numBlocksN + bc
			scale := params.Scales[blockIdx]
			zp := params.ZeroPoints[blockIdx]
			for r := rowStart; r < rowEnd; r++ {
				for c := colStart; c < colEnd; c++ {
					fvalues[r*n+c] = float32((float64(qvalues[r*n+c]) - float64(zp)) * scale)
				}
			}
		}
	}
	return fvalues, nil
}
