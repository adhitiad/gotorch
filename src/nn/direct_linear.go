package nn

import (
	"context"
	"fmt"
	"math/rand"
	"sync"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// DirectLinearConfig mengonfigurasi linear dense yang dieksekusi lewat
// compute.Registry langsung di atas tensor bobot (tanpa konversi float64
// per pemanggilan seperti jalur tape biasa).
type DirectLinearConfig struct {
	In       int64
	Out      int64
	Weight   *tensor.Tensor // bentuk [in, out], kontigu, milik modul
	Bias     bool
	DType    dtype.DType // dtype komputasi/output; kosong berarti Float32
	Registry *compute.Registry
}

// DirectLinear adalah transformasi affine y = xW (+ b) inference-only
// yang mengeksekusi matmul melalui compute.Registry (backend aktif
// dipilih registry: skalar referensi, SIMD bila build mendukung, atau
// BLAS bila dikonfigurasi). Output dibuat sebagai leaf variable pada
// tape seperti PackedLinear; backward tidak didukung.
type DirectLinear struct {
	*ModuleBase
	mu       sync.RWMutex
	In       int64
	Out      int64
	Bias     *Parameter
	weight   *tensor.Tensor
	registry *compute.Registry
	outDType dtype.DType
	useBias  bool
}

// NewDirectLinear membuat layer direct dari tensor bobot [in, out].
// Kepemilikan tensor berpindah ke modul pada panggilan ini (Close
// menutupnya pada jalur sukses); pada setiap jalur error konstruktor
// menutup tensor bobot sebelum mengembalikan error, sehingga tidak ada
// jalur yang membocorkannya. Close tensor idempoten, jadi pemanggil
// yang juga menutupnya pada error tidak berbahaya.
func NewDirectLinear(name string, config DirectLinearConfig) (*DirectLinear, error) {
	fail := func(err error) (*DirectLinear, error) {
		if config.Weight != nil {
			_ = config.Weight.Close()
		}
		return nil, err
	}
	if err := validateName(name); err != nil {
		return fail(err)
	}
	if config.In <= 0 || config.Out <= 0 {
		return fail(fmt.Errorf("%w: direct linear %q needs positive In and Out", errs.ErrInvalidShape, name))
	}
	if config.Registry == nil {
		return fail(fmt.Errorf("%w: direct linear %q needs a compute registry", errs.ErrInvalidArgument, name))
	}
	if config.Weight == nil {
		return fail(fmt.Errorf("%w: direct linear %q needs a weight tensor", errs.ErrInvalidArgument, name))
	}
	outDType := config.DType
	if outDType == dtype.Invalid {
		outDType = dtype.Float32
	}
	if outDType != dtype.Float32 && outDType != dtype.Float64 {
		return fail(fmt.Errorf("%w: direct linear %q dtype %s unsupported", errs.ErrUnsupportedDType, name, outDType))
	}
	meta, err := config.Weight.Metadata()
	if err != nil {
		return fail(err)
	}
	if meta.DType() != outDType {
		return fail(fmt.Errorf("%w: direct linear %q weight dtype %s, want %s", errs.ErrUnsupportedDType, name, meta.DType(), outDType))
	}
	if dims := meta.Shape().Dims(); len(dims) != 2 || dims[0] != config.In || dims[1] != config.Out {
		return fail(fmt.Errorf("%w: direct linear %q weight shape %v, want [%d %d]", errs.ErrInvalidShape, name, dims, config.In, config.Out))
	}
	base, err := NewModule(name)
	if err != nil {
		return fail(err)
	}
	layer := &DirectLinear{
		ModuleBase: base,
		In:         config.In,
		Out:        config.Out,
		weight:     config.Weight,
		registry:   config.Registry,
		outDType:   outDType,
		useBias:    config.Bias,
	}
	if config.Bias {
		bias, err := createParameter("bias", outDType, []int64{config.Out}, rand.New(rand.NewSource(1)), func(_ *rand.Rand, value *tensor.Tensor) error {
			return Zeros(value)
		})
		if err != nil {
			_ = base.Close()
			return fail(err)
		}
		if err := base.RegisterParameter("bias", bias); err != nil {
			_ = bias.Close()
			_ = base.Close()
			return fail(err)
		}
		layer.Bias = bias
	}
	return layer, nil
}

// InputDim mengembalikan dimensi masukan layer.
func (l *DirectLinear) InputDim() int64 {
	if l == nil {
		return 0
	}
	return l.In
}

// OutputDim mengembalikan dimensi keluaran layer.
func (l *DirectLinear) OutputDim() int64 {
	if l == nil {
		return 0
	}
	return l.Out
}

// Close menutup modul dan tensor bobot miliknya. Forward konkuren
// selesai lebih dulu (kunci tulis menunggu pembaca), dan pemakaian
// sesudah Close ditolak ErrInvalidState.
func (l *DirectLinear) Close() error {
	if l == nil {
		return nil
	}
	var firstErr error
	l.mu.Lock()
	if l.weight != nil {
		if err := l.weight.Close(); err != nil {
			firstErr = err
		}
		l.weight = nil
	}
	l.mu.Unlock()
	if err := l.ModuleBase.Close(); err != nil && firstErr == nil {
		firstErr = err
	}
	return firstErr
}

func tensorArgument(t *tensor.Tensor) (compute.Argument, error) {
	meta, err := t.Metadata()
	if err != nil {
		return compute.Argument{}, err
	}
	st, offset, err := t.Storage()
	if err != nil {
		return compute.Argument{}, err
	}
	return compute.Argument{Metadata: meta, Storage: st, Offset: offset}, nil
}

// Forward menjalankan matmul registry untuk input rank-2 [batch, in]
// float dengan dtype yang sama dengan bobot, menghasilkan leaf variable.
func (l *DirectLinear) Forward(ctx *Context, input *autograd.Variable) (*autograd.Variable, error) {
	if l == nil || l.ModuleBase == nil || ctx == nil || ctx.Tape == nil || input == nil {
		return nil, errs.ErrInvalidArgument
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.IsClosed() || l.weight == nil {
		return nil, fmt.Errorf("%w: direct linear %q is closed", errs.ErrInvalidState, l.Name())
	}
	inTensor, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer inTensor.Close()
	inMeta, err := inTensor.Metadata()
	if err != nil {
		return nil, err
	}
	dims := inMeta.Shape().Dims()
	if len(dims) != 2 || dims[1] != l.In {
		return nil, fmt.Errorf("%w: direct linear input %v, want (*, %d)", errs.ErrInvalidShape, dims, l.In)
	}
	if inMeta.DType() != l.outDType {
		return nil, fmt.Errorf("%w: direct linear input dtype %s, want %s", errs.ErrUnsupportedDType, inMeta.DType(), l.outDType)
	}
	rows := dims[0]
	outTensor, err := tensor.NewTensor(l.outDType, rows, l.Out)
	if err != nil {
		return nil, err
	}
	inArg, err := tensorArgument(inTensor)
	if err != nil {
		_ = outTensor.Close()
		return nil, err
	}
	wArg, err := tensorArgument(l.weight)
	if err != nil {
		_ = outTensor.Close()
		return nil, err
	}
	outArg, err := tensorArgument(outTensor)
	if err != nil {
		_ = outTensor.Close()
		return nil, err
	}
	spec := compute.KernelSpec{Operation: compute.OpMatMul, DType: l.outDType, Layout: tensor.LayoutContiguous}
	if err := l.registry.Execute(context.Background(), spec, compute.Invocation{
		Inputs:  []compute.Argument{inArg, wArg},
		Outputs: []compute.Argument{outArg},
	}); err != nil {
		_ = outTensor.Close()
		return nil, fmt.Errorf("direct linear %q: %w", l.Name(), err)
	}
	if l.useBias {
		if err := l.addBias(ctx, outTensor); err != nil {
			_ = outTensor.Close()
			return nil, err
		}
	}
	variable, err := ctx.Tape.NewVariable(outTensor, false)
	_ = outTensor.Close()
	if err != nil {
		return nil, err
	}
	return variable, nil
}

func (l *DirectLinear) addBias(ctx *Context, out *tensor.Tensor) error {
	biasVar, err := ctx.Variable(l.Bias)
	if err != nil {
		return err
	}
	biasTensor, err := biasVar.Value()
	if err != nil {
		return err
	}
	defer biasTensor.Close()
	switch l.outDType {
	case dtype.Float32:
		values, err := tensor.Read[float32](out)
		if err != nil {
			return err
		}
		biasValues, err := tensor.Read[float32](biasTensor)
		if err != nil {
			return err
		}
		cols := int(l.Out)
		for i := range values {
			values[i] += biasValues[i%cols]
		}
		return tensor.Write(out, values)
	case dtype.Float64:
		values, err := tensor.Read[float64](out)
		if err != nil {
			return err
		}
		biasValues, err := tensor.Read[float64](biasTensor)
		if err != nil {
			return err
		}
		cols := int(l.Out)
		for i := range values {
			values[i] += biasValues[i%cols]
		}
		return tensor.Write(out, values)
	default:
		return fmt.Errorf("%w: direct linear dtype %s unsupported for bias", errs.ErrUnsupportedDType, l.outDType)
	}
}
