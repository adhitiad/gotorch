package nn

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PackedLinearConfig mengonfigurasi layer linear dengan bobot packed GGML.
type PackedLinearConfig struct {
	In     int64
	Out    int64
	Type   compute.PackedGGMLType
	Packed []byte
	Bias   bool
	DType  dtype.DType // dtype output; kosong berarti Float32
}

// PackedMatVecWeight adalah kontrak bobot packed inference-only yang dapat
// menghitung y = W x dengan W [out,in] tanpa materialisasi dense.
// Implementasi konkret ada di paket kuantisasi (GPTQ/AWQ/EXL2).
type PackedMatVecWeight interface {
	InFeatures() int64
	OutFeatures() int64
	MatVec(x []float32, out []float32) error
}

// PackedLinear adalah transformasi affine y = xWᵀ (+ b) dengan W dalam
// format packed GGML. Forward menghitung per baris langsung dari packed
// bytes via kernel compute.PackedMatVec tanpa pernah membangun salinan
// float penuh dari matriks bobot.
//
// PackedLinear adalah modul inference-only: bobot packed bukan Parameter
// dan output dibuat sebagai leaf variable pada tape, sehingga gradien
// autograd tidak mengalir melalui bobot packed. Backward melalui modul
// ini tidak didukung.
type PackedLinear struct {
	*ModuleBase
	In         int64
	Out        int64
	Bias       *Parameter
	packedType compute.PackedGGMLType
	packed     []byte
	// weight adalah bobot packed generik (GPTQ/AWQ/EXL2). Bila diisi,
	// packedType/packed GGML tidak dipakai.
	weight   PackedMatVecWeight
	outDType dtype.DType
	useBias  bool
}

// NewPackedLinear membuat layer packed linear dari byte packed terformat
// yang panjangnya harus persis PackedRowBytes(Type,In)*Out.
func NewPackedLinear(name string, config PackedLinearConfig) (*PackedLinear, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	if config.In <= 0 || config.Out <= 0 {
		return nil, fmt.Errorf("%w: packed linear %q needs positive In and Out", errs.ErrInvalidShape, name)
	}
	rowBytes, err := compute.PackedRowBytes(config.Type, config.In)
	if err != nil {
		return nil, fmt.Errorf("packed linear %q: %w", name, err)
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if rowBytes > maxInt64/config.Out {
		return nil, fmt.Errorf("%w: packed linear %q byte size overflow", errs.ErrShapeOverflow, name)
	}
	if int64(len(config.Packed)) != rowBytes*config.Out {
		return nil, fmt.Errorf("%w: packed linear %q packed %d bytes, want %d", errs.ErrInvalidArgument, name, len(config.Packed), rowBytes*config.Out)
	}
	outDType := config.DType
	if outDType == dtype.Invalid {
		outDType = dtype.Float32
	}
	if outDType != dtype.Float32 && outDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: packed linear %q output dtype %s unsupported", errs.ErrUnsupportedDType, name, outDType)
	}
	base, err := NewModule(name)
	if err != nil {
		return nil, err
	}
	layer := &PackedLinear{
		ModuleBase: base,
		In:         config.In,
		Out:        config.Out,
		packedType: config.Type,
		packed:     append([]byte(nil), config.Packed...),
		outDType:   outDType,
		useBias:    config.Bias,
	}
	if config.Bias {
		bias, err := createParameter("bias", outDType, []int64{config.Out}, rand.New(rand.NewSource(1)), func(_ *rand.Rand, value *tensor.Tensor) error {
			return Zeros(value)
		})
		if err != nil {
			_ = base.Close()
			return nil, err
		}
		if err := base.RegisterParameter("bias", bias); err != nil {
			_ = bias.Close()
			_ = base.Close()
			return nil, err
		}
		layer.Bias = bias
	}
	return layer, nil
}

// NewPackedLinearFromWeight membangun layer packed generik dari bobot
// MatVec inference-only (mis. GPTQ/AWQ/EXL2). Bobot tidak disalin ke dense;
// layer ini inference-only seperti varian GGML.
func NewPackedLinearFromWeight(name string, weight PackedMatVecWeight, bias bool, outDType dtype.DType) (*PackedLinear, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	if weight == nil || weight.InFeatures() <= 0 || weight.OutFeatures() <= 0 {
		return nil, fmt.Errorf("%w: packed linear %q needs a positive-size weight", errs.ErrInvalidShape, name)
	}
	if outDType == dtype.Invalid {
		outDType = dtype.Float32
	}
	if outDType != dtype.Float32 && outDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: packed linear %q output dtype %s unsupported", errs.ErrUnsupportedDType, name, outDType)
	}
	base, err := NewModule(name)
	if err != nil {
		return nil, err
	}
	layer := &PackedLinear{
		ModuleBase: base,
		In:         weight.InFeatures(),
		Out:        weight.OutFeatures(),
		weight:     weight,
		outDType:   outDType,
		useBias:    bias,
	}
	if bias {
		biasParam, err := createParameter("bias", outDType, []int64{layer.Out}, rand.New(rand.NewSource(1)), func(_ *rand.Rand, value *tensor.Tensor) error {
			return Zeros(value)
		})
		if err != nil {
			_ = base.Close()
			return nil, err
		}
		if err := base.RegisterParameter("bias", biasParam); err != nil {
			_ = biasParam.Close()
			_ = base.Close()
			return nil, err
		}
		layer.Bias = biasParam
	}
	return layer, nil
}

// InputDim mengembalikan dimensi masukan layer.
func (l *PackedLinear) InputDim() int64 {
	if l == nil {
		return 0
	}
	return l.In
}

// OutputDim mengembalikan dimensi keluaran layer.
func (l *PackedLinear) OutputDim() int64 {
	if l == nil {
		return 0
	}
	return l.Out
}

// PackedType mengembalikan tipe packed bobot layer.
func (l *PackedLinear) PackedType() compute.PackedGGMLType {
	if l == nil {
		return 0
	}
	return l.packedType
}

// PackedBytes mengembalikan salinan byte packed bobot layer.
func (l *PackedLinear) PackedBytes() []byte {
	if l == nil {
		return nil
	}
	return append([]byte(nil), l.packed...)
}

// Forward menjalankan transformasi packed untuk input rank-2 [batch,in].
// Input dibaca sebagai float64 (readTensorData) lalu dikonversi per elemen
// ke float32 untuk kernel packed. Output dibuat sebagai leaf variable
// pada tape (inference-only, lihat dokumentasi tipe).
func (l *PackedLinear) Forward(ctx *Context, input *autograd.Variable) (*autograd.Variable, error) {
	if l == nil || l.ModuleBase == nil || ctx == nil || ctx.Tape == nil || input == nil {
		return nil, errs.ErrInvalidArgument
	}
	if l.IsClosed() {
		return nil, fmt.Errorf("%w: packed linear %q is closed", errs.ErrInvalidState, l.Name())
	}
	inputData, err := variableData(input)
	if err != nil {
		return nil, err
	}
	if len(inputData.dims) != 2 || inputData.dims[1] != l.In {
		return nil, fmt.Errorf("%w: packed linear input %v, want (*, %d)", errs.ErrInvalidShape, inputData.dims, l.In)
	}
	var biasValues []float64
	if l.useBias {
		biasVariable, err := ctx.Variable(l.Bias)
		if err != nil {
			return nil, err
		}
		biasData, err := variableData(biasVariable)
		if err != nil {
			return nil, err
		}
		biasValues = biasData.values
	}

	batch := inputData.dims[0]
	outValues := make([]float64, 0, int(batch*l.Out))
	rowF32 := make([]float32, int(l.In))
	rowOut := make([]float32, int(l.Out))
	for row := int64(0); row < batch; row++ {
		base := row * l.In
		for i := int64(0); i < l.In; i++ {
			rowF32[i] = float32(inputData.values[base+i])
		}
		var outRow []float32
		if l.weight != nil {
			if err := l.weight.MatVec(rowF32, rowOut); err != nil {
				return nil, fmt.Errorf("packed linear %q: %w", l.Name(), err)
			}
			outRow = rowOut
		} else {
			var err error
			outRow, err = compute.PackedMatVec(rowF32, l.packed, l.packedType, int(l.In), int(l.Out))
			if err != nil {
				return nil, fmt.Errorf("packed linear %q: %w", l.Name(), err)
			}
		}
		for j, value := range outRow {
			sum := float64(value)
			if l.useBias {
				sum += biasValues[j]
			}
			outValues = append(outValues, sum)
		}
	}

	outputData := tensorData{values: outValues, dtype: l.outDType, dims: []int64{batch, l.Out}}
	outTensor, err := outputData.tensor()
	if err != nil {
		return nil, err
	}
	variable, err := ctx.Tape.NewVariable(outTensor, false)
	_ = outTensor.Close()
	if err != nil {
		return nil, err
	}
	return variable, nil
}
