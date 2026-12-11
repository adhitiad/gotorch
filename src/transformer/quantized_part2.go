package transformer

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (q *QuantizedLinear) affineParams() (quantization.QuantParams, error) {
	scalesTensor := q.scales.Value()
	if scalesTensor == nil {
		return quantization.QuantParams{}, errs.ErrInvalidState
	}
	scales32, err := tensor.Read[float32](scalesTensor)
	if err != nil {
		return quantization.QuantParams{}, err
	}
	scales := make([]float64, len(scales32))
	for i, v := range scales32 {
		scales[i] = float64(v)
	}
	params := q.affine
	params.Scales = scales
	if q.zeroPoints != nil {
		zpTensor := q.zeroPoints.Value()
		if zpTensor == nil {
			return quantization.QuantParams{}, errs.ErrInvalidState
		}
		zps, err := tensor.Read[int64](zpTensor)
		if err != nil {
			return quantization.QuantParams{}, err
		}
		params.ZeroPoints = zps
	}
	return params, nil
}

func (q *QuantizedLinear) codesBytes() ([]byte, error) {
	t := q.codes.Value()
	if t == nil {
		return nil, errs.ErrInvalidState
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Uint8:
		return tensor.Read[uint8](t)
	case dtype.Int8:
		vals, err := tensor.Read[int8](t)
		if err != nil {
			return nil, err
		}
		out := make([]byte, len(vals))
		for i, v := range vals {
			out[i] = byte(v)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: codes dtype %s", errs.ErrUnsupportedDType, meta.DType())
	}
}

// DequantizeWeight mengembalikan bobot terdequantisasi dalam dtype
// komputasi layer. Pemanggil memiliki tensor hasil dan harus menutupnya.
func (q *QuantizedLinear) DequantizeWeight() (*tensor.Tensor, error) {
	if q == nil || q.codes == nil {
		return nil, errs.ErrInvalidState
	}
	codesTensor := q.codes.Value()
	if codesTensor == nil {
		return nil, errs.ErrInvalidState
	}
	var decoded *tensor.Tensor
	var err error
	switch q.format {
	case QuantizedFormatInt8:
		params, perr := q.affineParams()
		if perr != nil {
			return nil, perr
		}
		decoded, err = quantization.DequantizeInt8(codesTensor, params)
	case QuantizedFormatInt4:
		// DequantizeInt4 pada paket quantization tidak dapat memulihkan
		// grouping per-channel dari tensor byte terpack (dimensi aslinya
		// hilang), jadi unpack dan penerapan skala per-baris dilakukan
		// manual di sini dengan metadata yang kita simpan sendiri.
		params, perr := q.affineParams()
		if perr != nil {
			return nil, perr
		}
		packed, rerr := tensor.Read[uint8](codesTensor)
		if rerr != nil {
			return nil, rerr
		}
		numel := int(q.outDim * q.inDim)
		values := make([]float32, numel)
		for i := 0; i < numel; i++ {
			b := packed[i/2]
			var nibble uint8
			if i%2 == 0 {
				nibble = b >> 4
			} else {
				nibble = b & 0x0F
			}
			quantizedValue := int64(nibble) - 8
			row := int64(i) / q.inDim
			values[i] = float32((float64(quantizedValue) - float64(params.ZeroPoints[row])) * params.Scales[row])
		}
		decoded, err = float32Tensor([]int64{q.outDim, q.inDim}, values)
	case QuantizedFormatNF4:
		blocked, berr := q.blockedNF4()
		if berr != nil {
			return nil, berr
		}
		decoded, err = quantization.DequantizeNF4Blocked(blocked)
	case QuantizedFormatFP4:
		blocked, berr := q.blockedFP4()
		if berr != nil {
			return nil, berr
		}
		decoded, err = quantization.DequantizeFP4Blocked(blocked)
	default:
		return nil, fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, q.format)
	}
	if err != nil {
		return nil, err
	}
	if q.compute == dtype.Float64 {
		meta, merr := decoded.Metadata()
		if merr != nil {
			_ = decoded.Close()
			return nil, merr
		}
		if meta.DType() == dtype.Float64 {
			return decoded, nil
		}
		values, rerr := tensor.Read[float32](decoded)
		if rerr != nil {
			_ = decoded.Close()
			return nil, rerr
		}
		_ = decoded.Close()
		f64 := make([]float64, len(values))
		for i, v := range values {
			f64[i] = float64(v)
		}
		return tensor.From(f64, q.outDim, q.inDim)
	}
	return decoded, nil
}

func (q *QuantizedLinear) blockedNF4() (*quantization.NF4BlockedTensor, error) {
	packed, err := q.codesBytes()
	if err != nil {
		return nil, err
	}
	scales, err := tensor.Read[float32](q.scales.Value())
	if err != nil {
		return nil, err
	}
	return &quantization.NF4BlockedTensor{
		Dims:      []int64{q.outDim, q.inDim},
		BlockSize: q.blockSize,
		Absmaxes:  scales,
		Packed:    packed,
	}, nil
}

func (q *QuantizedLinear) blockedFP4() (*quantization.FP4BlockedTensor, error) {
	packed, err := q.codesBytes()
	if err != nil {
		return nil, err
	}
	scales, err := tensor.Read[float32](q.scales.Value())
	if err != nil {
		return nil, err
	}
	return &quantization.FP4BlockedTensor{
		Dims:      []int64{q.outDim, q.inDim},
		BlockSize: q.blockSize,
		Absmaxes:  scales,
		Packed:    packed,
	}, nil
}

// StorageBytes mengembalikan total byte penyimpanan layer ini (kode,
// skala, titik-nol, bias) berdasarkan metadata tensor tersimpan.
func (q *QuantizedLinear) StorageBytes() int64 {
	if q == nil {
		return 0
	}
	total := int64(0)
	addTensor := func(t *tensor.Tensor) {
		if t == nil {
			return
		}
		meta, err := t.Metadata()
		if err != nil {
			return
		}
		numel, err := meta.Numel()
		if err != nil {
			return
		}
		size, err := meta.DType().Size()
		if err != nil {
			return
		}
		if numel > 0 && size > 0 && numel <= math.MaxInt64/size {
			if total <= math.MaxInt64-numel*size {
				total += numel * size
			}
		}
	}
	if q.codes != nil {
		addTensor(q.codes.Value())
	}
	if q.scales != nil {
		addTensor(q.scales.Value())
	}
	if q.zeroPoints != nil {
		addTensor(q.zeroPoints.Value())
	}
	if q.bias != nil {
		addTensor(q.bias.Value())
	}
	return total
}

// Forward menjalankan proyeksi pada input [batch, inDim] seperti
// nn.Linear melalui kernel fused dekuantisasi+matmul (x @ Wᵀ tanpa
// mematerialisasi W dense), ditambah bias bila ada. Input wajib memakai
// dtype komputasi layer.
func (q *QuantizedLinear) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if q == nil || q.ModuleBase == nil || ctx == nil || ctx.Tape == nil || input == nil {
		return nil, errs.ErrInvalidArgument
	}
	// Spec fused di-cache sekali dan tidak bergantung pada tensor hidup,
	// sehingga tanpa guard ini layer yang sudah ditutup masih bisa
	// melakukan forward. Close bersifat terminal untuk semua modul.
	if q.codes == nil || q.codes.Value() == nil {
		return nil, errs.ErrInvalidState
	}
	return q.forwardFused(ctx, input)
}
