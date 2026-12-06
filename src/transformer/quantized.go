package transformer

import (
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/autograd"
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
	specOnce   sync.Once
	specCache  *fusedWeightSpec
	specErr    error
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
