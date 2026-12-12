package transformer

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Format kuantisasi bobot yang didukung QuantizedLinear.
const (
	QuantizedFormatInt8 = "int8"
	QuantizedFormatInt4 = "int4"
	QuantizedFormatNF4  = "nf4"
	QuantizedFormatFP4  = "fp4"
)

// QuantizedLinearConfig mengonfigurasi kuantisasi weight-only satu Linear.
type QuantizedLinearConfig struct {
	// Format adalah "int8", "int4", "nf4", atau "fp4".
	Format string
	// GroupSize adalah ukuran blok elemen untuk NF4/FP4 blocked
	// (0 berarti default 64). Untuk format affine int8/int4 granularitas
	// adalah per baris (per channel keluaran) sehingga field ini diabaikan.
	GroupSize int64
	// ComputeDType adalah dtype aktivasi dan dekuantisasi. Invalid berarti
	// ikut dtype Linear sumber. Hanya float32/float64.
	ComputeDType dtype.DType
}

// Validate memeriksa konfigurasi kuantisasi.
func (c QuantizedLinearConfig) Validate() error {
	switch c.Format {
	case QuantizedFormatInt8, QuantizedFormatInt4:
	case QuantizedFormatNF4, QuantizedFormatFP4:
		if c.GroupSize < 0 {
			return fmt.Errorf("%w: group size must not be negative, got %d", errs.ErrInvalidArgument, c.GroupSize)
		}
	default:
		return fmt.Errorf("%w: unsupported quantization format %q (want int8, int4, nf4, fp4)", errs.ErrInvalidArgument, c.Format)
	}
	switch c.ComputeDType {
	case dtype.Invalid, dtype.Float32, dtype.Float64:
	default:
		return fmt.Errorf("%w: compute dtype %v not supported (float32/float64 only)", errs.ErrUnsupportedDType, c.ComputeDType)
	}
	return nil
}

func (c QuantizedLinearConfig) resolvedGroupSize() int64 {
	if c.GroupSize > 0 {
		return c.GroupSize
	}
	return 64
}

// QuantizedLinear adalah proyeksi linear weight-only terkuantisasi.
// Bobot disimpan sebagai kode integer (parameter "weight_codes") plus
// skala (buffer "weight_scales") dan, untuk format affine, titik-nol
// (buffer "weight_zero_points"); bias bila ada tetap parameter terpisah
// ("bias") dalam dtype komputasi. Forward memakai kernel fused
// dekuantisasi+matmul (src/quantization) sebagai custom tape operation:
// bobot dense tidak dimaterialisasi, skala diterapkan terfaktor per
// baris/blok, dan gradien terhadap input dihitung kernel transpose fused.
// Bobot terkuantisasi tidak menerima gradien (requiresGrad=false pada
// kode); input tetap mengalir gradien melalui matmul. Pelatihan/adaptasi
// berada pada alur QLoRA/LoRA TASK_7, bukan pada layer ini.
type QuantizedLinear struct {
	*nn.ModuleBase
	codes      *nn.Parameter
	scales     *nn.Buffer
	zeroPoints *nn.Buffer
	bias       *nn.Parameter
	inDim      int64
	outDim     int64
	format     string
	blockSize  int64
	compute    dtype.DType
	affine     quantization.QuantParams
	// fusedSeq menghitung registrasi operasi fused per forward agar
	// backward setiap forward memakai spec bobot pada saat forward
	// itu dijalankan, bahkan bila bobot dimutasi di antara dua
	// forward pada tape yang sama (regresi D5-2).
	fusedSeq uint64
}

var _ Projector = (*QuantizedLinear)(nil)

// InputDim mengembalikan dimensi masukan.
func (q *QuantizedLinear) InputDim() int64 {
	if q == nil {
		return 0
	}
	return q.inDim
}

// OutputDim mengembalikan dimensi keluaran.
func (q *QuantizedLinear) OutputDim() int64 {
	if q == nil {
		return 0
	}
	return q.outDim
}

// Format mengembalikan format kuantisasi layer ini.
func (q *QuantizedLinear) Format() string {
	if q == nil {
		return ""
	}
	return q.format
}

func readWeightFloat32(t *tensor.Tensor) ([]float32, []int64, dtype.DType, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, nil, dtype.Invalid, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		return values, dims, meta.DType(), err
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, nil, dtype.Invalid, err
		}
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return out, dims, meta.DType(), nil
	default:
		return nil, nil, meta.DType(), fmt.Errorf("%w: weight dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func symmetricRowParams(values []float32, outDim, inDim int64, qmax float64) (scales []float64, zeroPoints []int64) {
	scales = make([]float64, outDim)
	zeroPoints = make([]int64, outDim)
	for row := int64(0); row < outDim; row++ {
		maxAbs := 0.0
		for col := int64(0); col < inDim; col++ {
			v := math.Abs(float64(values[row*inDim+col]))
			if v > maxAbs {
				maxAbs = v
			}
		}
		if maxAbs == 0 {
			scales[row] = 1
		} else {
			scales[row] = maxAbs / qmax
		}
	}
	return scales, zeroPoints
}

func float32Tensor(dims []int64, values []float32) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, values); err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

// QuantizeLinear mengkuantisasi bobot satu nn.Linear menjadi
// QuantizedLinear weight-only dengan nama modul yang sama.
func QuantizeLinear(source *nn.Linear, cfg QuantizedLinearConfig) (*QuantizedLinear, error) {
	if source == nil || source.Weight == nil {
		return nil, fmt.Errorf("%w: source linear and weight are required", errs.ErrInvalidArgument)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	weightTensor := source.Weight.Value()
	if weightTensor == nil {
		return nil, errs.ErrInvalidState
	}
	meta, err := weightTensor.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 {
		return nil, fmt.Errorf("%w: linear weight shape %v must be rank-2 [out, in]", errs.ErrInvalidShape, dims)
	}
	outDim, inDim := dims[0], dims[1]
	sourceDType := meta.DType()
	if sourceDType != dtype.Float32 && sourceDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: weight dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, sourceDType)
	}
	compute := cfg.ComputeDType
	if compute == dtype.Invalid {
		compute = sourceDType
	}
	values, _, _, err := readWeightFloat32(weightTensor)
	if err != nil {
		return nil, err
	}
	base, err := nn.NewModule(source.Name())
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*QuantizedLinear, error) {
		_ = base.Close()
		return nil, err
	}
	q := &QuantizedLinear{ModuleBase: base, inDim: inDim, outDim: outDim, format: cfg.Format, compute: compute}

	weight32, err := float32Tensor(dims, values)
	if err != nil {
		return fail(err)
	}
	defer weight32.Close()
	var codesTensor *tensor.Tensor
	var scalesTensor *tensor.Tensor
	var zeroPointsTensor *tensor.Tensor
	switch cfg.Format {
	case QuantizedFormatInt8, QuantizedFormatInt4:
		qmax := 127.0
		if cfg.Format == QuantizedFormatInt4 {
			qmax = 7
		}
		scales, zeroPoints := symmetricRowParams(values, outDim, inDim, qmax)
		q.affine = quantization.QuantParams{
			Scheme:     quantization.SchemePerChannel,
			Axis:       0,
			Scales:     scales,
			ZeroPoints: zeroPoints,
			Signedness: quantization.SignednessSigned,
			Rounding:   quantization.RoundingNearest,
		}
		if cfg.Format == QuantizedFormatInt8 {
			codesTensor, err = quantization.QuantizeInt8(weight32, q.affine)
		} else {
			codesTensor, err = quantization.QuantizeInt4(weight32, q.affine)
		}
		if err != nil {
			return fail(err)
		}
		scalesTensor, err = float32Tensor([]int64{outDim}, float64sTo32(scales))
		if err != nil {
			_ = codesTensor.Close()
			return fail(err)
		}
		zeroPointsTensor, err = tensor.From(zeroPoints, outDim)
		if err != nil {
			_ = codesTensor.Close()
			_ = scalesTensor.Close()
			return fail(err)
		}
	case QuantizedFormatNF4, QuantizedFormatFP4:
		blockSize := cfg.resolvedGroupSize()
		q.blockSize = blockSize
		if cfg.Format == QuantizedFormatNF4 {
			blocked, berr := quantization.QuantizeNF4Blocked(weight32, blockSize)
			if berr != nil {
				return fail(berr)
			}
			codesTensor, err = tensor.From(blocked.Packed, int64(len(blocked.Packed)))
			if err == nil {
				scalesTensor, err = float32Tensor([]int64{int64(len(blocked.Absmaxes))}, blocked.Absmaxes)
			}
		} else {
			blocked, berr := quantization.QuantizeFP4Blocked(weight32, blockSize)
			if berr != nil {
				return fail(berr)
			}
			codesTensor, err = tensor.From(blocked.Packed, int64(len(blocked.Packed)))
			if err == nil {
				scalesTensor, err = float32Tensor([]int64{int64(len(blocked.Absmaxes))}, blocked.Absmaxes)
			}
		}
		if err != nil {
			if codesTensor != nil {
				_ = codesTensor.Close()
			}
			return fail(err)
		}
	}
	codesParam, err := nn.NewParameter("weight_codes", codesTensor, false)
	_ = codesTensor.Close()
	if err != nil {
		if scalesTensor != nil {
			_ = scalesTensor.Close()
		}
		if zeroPointsTensor != nil {
			_ = zeroPointsTensor.Close()
		}
		return fail(err)
	}
	q.codes = codesParam
	if err := base.RegisterParameter("weight_codes", codesParam); err != nil {
		_ = codesParam.Close()
		return fail(err)
	}
	scalesBuffer, err := nn.NewBuffer("weight_scales", scalesTensor, true)
	_ = scalesTensor.Close()
	if err != nil {
		return fail(err)
	}
	q.scales = scalesBuffer
	if err := base.RegisterBuffer("weight_scales", scalesBuffer); err != nil {
		_ = scalesBuffer.Close()
		return fail(err)
	}
	if zeroPointsTensor != nil {
		zpBuffer, zerr := nn.NewBuffer("weight_zero_points", zeroPointsTensor, true)
		_ = zeroPointsTensor.Close()
		if zerr != nil {
			return fail(zerr)
		}
		q.zeroPoints = zpBuffer
		if err := base.RegisterBuffer("weight_zero_points", zpBuffer); err != nil {
			_ = zpBuffer.Close()
			return fail(err)
		}
	}
	if source.Bias != nil {
		biasValue := source.Bias.Value()
		if biasValue == nil {
			return fail(errs.ErrInvalidState)
		}
		biasCopy, err := biasValue.Copy()
		if err != nil {
			return fail(err)
		}
		biasParam, err := nn.NewParameter("bias", biasCopy, true)
		_ = biasCopy.Close()
		if err != nil {
			return fail(err)
		}
		q.bias = biasParam
		if err := base.RegisterParameter("bias", biasParam); err != nil {
			_ = biasParam.Close()
			return fail(err)
		}
	}
	return q, nil
}

func float64sTo32(values []float64) []float32 {
	out := make([]float32, len(values))
	for i, v := range values {
		out[i] = float32(v)
	}
	return out
}
