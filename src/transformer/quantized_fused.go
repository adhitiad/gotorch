package transformer

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// fusedWeightSpec adalah representasi bobot terkuantisasi yang siap kernel
// fused: kode mentah plus skala/titik-nol per baris (format affine) atau
// absmax per blok (format blocked). Spec dibangun dari nilai parameter
// terkini pada setiap forward (tanpa cache) karena LoadStateDict dapat
// menulis kode/skala baru secara in-place.
type fusedWeightSpec struct {
	format     string
	codes      []byte
	scales     []float64
	zeroPoints []int64
	absmaxes   []float32
	blockSize  int64
}

// fusedSpecLazy membangun spec dari nilai parameter terkini pada setiap
// panggilan. Cache sekali-per-layer sebelumnya menjadi basi setelah
// LoadStateDict/Parameter.Update menulis kode/skala baru secara in-place,
// sehingga Forward diam-diam memakai bobot lama. Biaya salinan kode per
// forward adalah harga kebenaran untuk jalur fused ini.
func (q *QuantizedLinear) fusedSpecLazy() (*fusedWeightSpec, error) {
	return q.buildFusedSpec()
}

func (q *QuantizedLinear) buildFusedSpec() (*fusedWeightSpec, error) {
	switch q.format {
	case QuantizedFormatInt8:
		params, err := q.affineParams()
		if err != nil {
			return nil, err
		}
		codes, err := q.codesBytes()
		if err != nil {
			return nil, err
		}
		return &fusedWeightSpec{format: q.format, codes: codes, scales: params.Scales, zeroPoints: params.ZeroPoints}, nil
	case QuantizedFormatInt4:
		params, err := q.affineParams()
		if err != nil {
			return nil, err
		}
		packed, err := tensor.Read[uint8](q.codes.Value())
		if err != nil {
			return nil, err
		}
		return &fusedWeightSpec{format: q.format, codes: packed, scales: params.Scales, zeroPoints: params.ZeroPoints}, nil
	case QuantizedFormatNF4:
		blocked, err := q.blockedNF4()
		if err != nil {
			return nil, err
		}
		return &fusedWeightSpec{format: q.format, codes: blocked.Packed, absmaxes: blocked.Absmaxes, blockSize: blocked.BlockSize}, nil
	case QuantizedFormatFP4:
		blocked, err := q.blockedFP4()
		if err != nil {
			return nil, err
		}
		return &fusedWeightSpec{format: q.format, codes: blocked.Packed, absmaxes: blocked.Absmaxes, blockSize: blocked.BlockSize}, nil
	default:
		return nil, fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, q.format)
	}
}

func (s *fusedWeightSpec) matMulF32(x []float32, batch, inDim, outDim int64, out []float32) error {
	switch s.format {
	case QuantizedFormatInt8:
		return quantization.FusedMatMulInt8PerRow(x, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, out)
	case QuantizedFormatInt4:
		return quantization.FusedMatMulInt4PerRow(x, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, out)
	case QuantizedFormatNF4:
		return quantization.FusedMatMulNF4Blocked(x, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, out)
	case QuantizedFormatFP4:
		return quantization.FusedMatMulFP4Blocked(x, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, out)
	default:
		return fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, s.format)
	}
}

func (s *fusedWeightSpec) matMulF64(x []float64, batch, inDim, outDim int64, out []float64) error {
	switch s.format {
	case QuantizedFormatInt8:
		return quantization.FusedMatMulInt8PerRow(x, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, out)
	case QuantizedFormatInt4:
		return quantization.FusedMatMulInt4PerRow(x, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, out)
	case QuantizedFormatNF4:
		return quantization.FusedMatMulNF4Blocked(x, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, out)
	case QuantizedFormatFP4:
		return quantization.FusedMatMulFP4Blocked(x, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, out)
	default:
		return fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, s.format)
	}
}

func (s *fusedWeightSpec) transposeF32(dy []float32, batch, inDim, outDim int64, dx []float32) error {
	switch s.format {
	case QuantizedFormatInt8:
		return quantization.FusedMatMulInt8PerRowTranspose(dy, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, dx)
	case QuantizedFormatInt4:
		return quantization.FusedMatMulInt4PerRowTranspose(dy, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, dx)
	case QuantizedFormatNF4:
		return quantization.FusedMatMulNF4BlockedTranspose(dy, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, dx)
	case QuantizedFormatFP4:
		return quantization.FusedMatMulFP4BlockedTranspose(dy, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, dx)
	default:
		return fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, s.format)
	}
}

func (s *fusedWeightSpec) transposeF64(dy []float64, batch, inDim, outDim int64, dx []float64) error {
	switch s.format {
	case QuantizedFormatInt8:
		return quantization.FusedMatMulInt8PerRowTranspose(dy, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, dx)
	case QuantizedFormatInt4:
		return quantization.FusedMatMulInt4PerRowTranspose(dy, batch, inDim, outDim, s.codes, s.scales, s.zeroPoints, dx)
	case QuantizedFormatNF4:
		return quantization.FusedMatMulNF4BlockedTranspose(dy, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, dx)
	case QuantizedFormatFP4:
		return quantization.FusedMatMulFP4BlockedTranspose(dy, batch, inDim, outDim, s.codes, s.absmaxes, s.blockSize, dx)
	default:
		return fmt.Errorf("%w: unknown format %q", errs.ErrInvalidArgument, s.format)
	}
}

func (q *QuantizedLinear) fusedBackward(spec *fusedWeightSpec, gradOutput *tensor.Tensor, inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	if gradOutput == nil || len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := gradOutput.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || dims[1] != q.outDim {
		return nil, fmt.Errorf("%w: quantized linear grad output %v, want (*, %d)", errs.ErrInvalidShape, dims, q.outDim)
	}
	batch := dims[0]
	switch q.compute {
	case dtype.Float32:
		dy, err := tensor.Read[float32](gradOutput)
		if err != nil {
			return nil, err
		}
		dx := make([]float32, batch*q.inDim)
		if err := spec.transposeF32(dy, batch, q.inDim, q.outDim, dx); err != nil {
			return nil, err
		}
		out, err := tensor.From(dx, batch, q.inDim)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{out}, nil
	case dtype.Float64:
		dy, err := tensor.Read[float64](gradOutput)
		if err != nil {
			return nil, err
		}
		dx := make([]float64, batch*q.inDim)
		if err := spec.transposeF64(dy, batch, q.inDim, q.outDim, dx); err != nil {
			return nil, err
		}
		out, err := tensor.From(dx, batch, q.inDim)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{out}, nil
	default:
		return nil, fmt.Errorf("%w: compute dtype %v", errs.ErrUnsupportedDType, q.compute)
	}
}

// forwardFused menjalankan proyeksi melalui kernel fused dekuantisasi+matmul
// sebagai custom tape operation: bobot dense tidak pernah dimaterialisasi,
// dan gradien terhadap input dihitung kernel transpose fused yang sama.
func (q *QuantizedLinear) forwardFused(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	meta, err := value.Metadata()
	if err != nil {
		_ = value.Close()
		return nil, err
	}
	dims := meta.Shape().Dims()
	inDType := meta.DType()
	_ = value.Close()
	if len(dims) != 2 || dims[1] != q.inDim {
		return nil, fmt.Errorf("%w: quantized linear input %v, want (*, %d)", errs.ErrInvalidShape, dims, q.inDim)
	}
	if inDType != q.compute {
		return nil, fmt.Errorf("%w: quantized linear input dtype %s, want compute dtype %s", errs.ErrUnsupportedDType, inDType, q.compute)
	}
	batch := dims[0]
	spec, err := q.fusedSpecLazy()
	if err != nil {
		return nil, err
	}
	// Nama operasi unik per forward: tape mempertahankan registrasi
	// pertama untuk nama yang sama, sehingga nama per-layer akan
	// membuat backward forward berikutnya memakai spec forward
	// pertama secara diam-diam bila bobot dimutasi di antaranya.
	opName := fmt.Sprintf("transformer.quantized_linear.%p.%d", q, atomic.AddUint64(&q.fusedSeq, 1))
	operation := autograd.Operation{
		Name: opName,
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			return q.fusedBackward(spec, gradOutput, inputs)
		},
	}
	if err := ctx.Tape.RegisterOperation(operation); err != nil && !errors.Is(err, errs.ErrOperationAlreadyRegistered) {
		return nil, err
	}

	// Nilai input dibaca lewat snapshot variable yang sama yang diperiksa di atas.
	inputValue, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer inputValue.Close()
	var outTensor *tensor.Tensor
	switch q.compute {
	case dtype.Float32:
		x, err := tensor.Read[float32](inputValue)
		if err != nil {
			return nil, err
		}
		out := make([]float32, batch*q.outDim)
		if err := spec.matMulF32(x, batch, q.inDim, q.outDim, out); err != nil {
			return nil, err
		}
		outTensor, err = tensor.From(out, batch, q.outDim)
		if err != nil {
			return nil, err
		}
	case dtype.Float64:
		x, err := tensor.Read[float64](inputValue)
		if err != nil {
			return nil, err
		}
		out := make([]float64, batch*q.outDim)
		if err := spec.matMulF64(x, batch, q.inDim, q.outDim, out); err != nil {
			return nil, err
		}
		outTensor, err = tensor.From(out, batch, q.outDim)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("%w: compute dtype %v", errs.ErrUnsupportedDType, q.compute)
	}
	defer outTensor.Close()
	output, err := ctx.Tape.Apply(opName, []*autograd.Variable{input}, outTensor)
	if err != nil {
		return nil, err
	}
	if q.bias != nil {
		biasVar, err := ctx.Variable(q.bias)
		if err != nil {
			return nil, err
		}
		output, err = nn.BiasAdd(ctx, output, biasVar)
		if err != nil {
			return nil, err
		}
	}
	return output, nil
}
