package distributed

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GradientSyncConfig mengatur sinkronisasi gradien hasil autograd lokal.
type GradientSyncConfig struct {
	// Averaging membagi gradien hasil all-reduce dengan world size.
	Averaging bool
	// AllowMissingGradients memperlakukan parameter tanpa gradien sebagai nol.
	// Tanpa opsi ini, parameter tanpa gradien menggagalkan sinkronisasi.
	AllowMissingGradients bool
	// PostScale mengalikan gradien setelah all-reduce. Nilai nol berarti 1.
	// Dipakai gradient accumulation untuk membagi dengan jumlah micro-batch.
	PostScale float64
}

// GradientSynchronizer menyatukan gradien autograd dari beberapa rank menjadi
// satu gradien global yang identik di setiap rank.
type GradientSynchronizer struct {
	executor  CollectiveExecutor
	worldSize uint32
	config    GradientSyncConfig
}

// NewGradientSynchronizer membuat synchronizer untuk world size tertentu.
// Executor boleh nil hanya untuk world size 1.
func NewGradientSynchronizer(executor CollectiveExecutor, worldSize uint32, config GradientSyncConfig) (*GradientSynchronizer, error) {
	if worldSize == 0 {
		return nil, fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if worldSize > 1 && executor == nil {
		return nil, fmt.Errorf("%w: collective executor is required for world size %d", errs.ErrInvalidArgument, worldSize)
	}
	if math.IsNaN(config.PostScale) || math.IsInf(config.PostScale, 0) || config.PostScale < 0 {
		return nil, fmt.Errorf("%w: gradient post scale %g is invalid", errs.ErrInvalidArgument, config.PostScale)
	}
	return &GradientSynchronizer{executor: executor, worldSize: worldSize, config: config}, nil
}

// WorldSize mengembalikan world size synchronizer.
func (g *GradientSynchronizer) WorldSize() uint32 {
	if g == nil {
		return 0
	}
	return g.worldSize
}

// Config mengembalikan konfigurasi synchronizer.
func (g *GradientSynchronizer) Config() GradientSyncConfig {
	if g == nil {
		return GradientSyncConfig{}
	}
	return g.config
}

// Sync menangkap gradien dari nn.Context, melakukan all-reduce, lalu menulis
// hasilnya kembali ke Context. Penulisan gradien dilakukan setelah payload
// tervalidasi sehingga kegagalan tidak meninggalkan gradien setengah jadi.
func (g *GradientSynchronizer) Sync(ctx context.Context, nnCtx *nn.Context, parameters []nn.NamedParameter) error {
	if g == nil {
		return fmt.Errorf("%w: gradient synchronizer must not be nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: context must not be nil", errs.ErrInvalidArgument)
	}
	if nnCtx == nil {
		return fmt.Errorf("%w: nn context must not be nil", errs.ErrInvalidArgument)
	}

	layout, err := newParameterLayout(parameters)
	if err != nil {
		return err
	}
	data, err := layout.captureGradients(nnCtx, g.config.AllowMissingGradients)
	if err != nil {
		return err
	}

	if g.worldSize > 1 {
		result, err := g.executor.AllReduce(ctx, &Tensor{
			Data:  data,
			DType: layout.dtype.String(),
			Shape: []int64{int64(layout.total)},
		})
		if err != nil {
			return fmt.Errorf("all reduce gradients: %w", err)
		}
		if result == nil || result.DType != layout.dtype.String() || len(result.Data) != layout.byteLength() {
			return fmt.Errorf("%w: gradient all-reduce returned an inconsistent payload", errs.ErrInvalidState)
		}
		data = result.Data
		if g.config.Averaging {
			scaleFloatBytes(data, layout.dtype, 1/float64(g.worldSize))
		}
	}

	if g.config.PostScale != 0 && g.config.PostScale != 1 {
		scaleFloatBytes(data, layout.dtype, g.config.PostScale)
	}
	return layout.applyGradients(nnCtx, data)
}

// parameterLayout adalah urutan parameter deterministik yang dipakai bersama
// oleh gradient synchronization dan parameter broadcast.
type parameterLayout struct {
	names  []string
	params []*nn.Parameter
	dtype  dtype.DType
	shapes [][]int64
	counts []int
	total  int
}

func newParameterLayout(parameters []nn.NamedParameter) (*parameterLayout, error) {
	if len(parameters) == 0 {
		return nil, fmt.Errorf("%w: at least one parameter is required", errs.ErrInvalidArgument)
	}
	ordered := append([]nn.NamedParameter(nil), parameters...)
	sort.SliceStable(ordered, func(i, j int) bool { return ordered[i].Name < ordered[j].Name })

	layout := &parameterLayout{dtype: dtype.Invalid}
	for index, named := range ordered {
		if named.Name == "" || named.Parameter == nil {
			return nil, fmt.Errorf("%w: parameter %d has no name or value", errs.ErrInvalidArgument, index)
		}
		if index > 0 && ordered[index-1].Name == named.Name {
			return nil, fmt.Errorf("%w: duplicate parameter %q", errs.ErrInvalidArgument, named.Name)
		}

		value := named.Parameter.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: parameter %q is closed", errs.ErrInvalidState, named.Name)
		}
		metadata, err := value.Metadata()
		if err != nil {
			return nil, fmt.Errorf("read parameter %q metadata: %w", named.Name, err)
		}
		elementType := metadata.DType()
		if elementType != dtype.Float32 && elementType != dtype.Float64 {
			return nil, fmt.Errorf("%w: parameter %q has dtype %s", errs.ErrUnsupportedDType, named.Name, elementType)
		}
		if layout.dtype == dtype.Invalid {
			layout.dtype = elementType
		} else if layout.dtype != elementType {
			return nil, fmt.Errorf("%w: parameter %q dtype %s differs from %s", errs.ErrUnsupportedDType, named.Name, elementType, layout.dtype)
		}
		dims := append([]int64(nil), metadata.Shape().Dims()...)

		count, err := checkedElementCount(dims)
		if err != nil {
			return nil, fmt.Errorf("parameter %q: %w", named.Name, err)
		}
		if layout.total > math.MaxInt-count {
			return nil, fmt.Errorf("%w: parameter element count overflows int", errs.ErrShapeOverflow)
		}
		layout.names = append(layout.names, named.Name)
		layout.params = append(layout.params, named.Parameter)
		layout.shapes = append(layout.shapes, dims)
		layout.counts = append(layout.counts, count)
		layout.total += count
	}
	return layout, nil
}

func checkedElementCount(dims []int64) (int, error) {
	count := 1
	for _, dim := range dims {
		if dim < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, dim)
		}
		if dim == 0 {
			return 0, nil
		}
		if int64(count) > math.MaxInt64/dim {
			return 0, fmt.Errorf("%w: element count overflow", errs.ErrShapeOverflow)
		}
		count *= int(dim)
	}
	return count, nil
}

func (l *parameterLayout) elementSize() int {
	if l.dtype == dtype.Float64 {
		return 8
	}
	return 4
}

func (l *parameterLayout) byteLength() int {
	return l.total * l.elementSize()
}

func (l *parameterLayout) captureGradients(ctx *nn.Context, allowMissing bool) ([]byte, error) {
	data := make([]byte, 0, l.byteLength())
	for index, parameter := range l.params {
		gradient, err := ctx.Gradient(parameter)
		if err != nil {
			if errors.Is(err, errs.ErrNoGradient) {
				if !allowMissing {
					return nil, fmt.Errorf("%w: parameter %q has no gradient", errs.ErrNoGradient, l.names[index])
				}
				data = append(data, make([]byte, l.counts[index]*l.elementSize())...)
				continue
			}
			return nil, fmt.Errorf("read gradient %q: %w", l.names[index], err)
		}
		raw, err := readFloatTensorBytes(gradient)
		gradient.Close()
		if err != nil {
			return nil, fmt.Errorf("read gradient %q: %w", l.names[index], err)
		}
		if len(raw) != l.counts[index]*l.elementSize() {
			return nil, fmt.Errorf("%w: gradient %q has %d bytes, want %d", errs.ErrGradientShapeMismatch,
				l.names[index], len(raw), l.counts[index]*l.elementSize())
		}
		data = append(data, raw...)
	}
	return data, nil
}

type pendingGradient struct {
	set  func(*tensor.Tensor) error
	grad *tensor.Tensor
	old  *tensor.Tensor
}

func (l *parameterLayout) applyGradients(ctx *nn.Context, data []byte) error {
	if len(data) != l.byteLength() {
		return fmt.Errorf("%w: gradient payload has %d bytes, want %d", errs.ErrGradientShapeMismatch, len(data), l.byteLength())
	}

	pending := make([]pendingGradient, 0, len(l.params))
	offset := 0
	for index := range l.params {
		size := l.counts[index] * l.elementSize()
		gradient, err := tensorFromFloatBytes(l.dtype, l.shapes[index], data[offset:offset+size])
		if err != nil {
			closePendingGradients(pending)
			return fmt.Errorf("build gradient %q: %w", l.names[index], err)
		}
		variable, err := ctx.Variable(l.params[index])
		if err != nil {
			gradient.Close()
			closePendingGradients(pending)
			return fmt.Errorf("bind gradient %q: %w", l.names[index], err)
		}
		old, oldErr := variable.Grad()
		if oldErr != nil && !errors.Is(oldErr, errs.ErrNoGradient) {
			gradient.Close()
			closePendingGradients(pending)
			return fmt.Errorf("read previous gradient %q: %w", l.names[index], oldErr)
		}
		pending = append(pending, pendingGradient{set: variable.SetGrad, grad: gradient, old: old})
		offset += size
	}

	for index := range pending {
		if err := pending[index].set(pending[index].grad); err != nil {
			rollbackGradients(pending[:index])
			closePendingGradients(pending[index:])
			return fmt.Errorf("set gradient %q: %w", l.names[index], err)
		}
		pending[index].grad = nil
	}
	for index := range pending {
		if pending[index].old != nil {
			pending[index].old.Close()
		}
	}
	return nil
}

func rollbackGradients(pending []pendingGradient) {
	for index := len(pending) - 1; index >= 0; index-- {
		_ = pending[index].set(pending[index].old)
		pending[index].old = nil
	}
}

func closePendingGradients(pending []pendingGradient) {
	for index := range pending {
		if pending[index].grad != nil {
			pending[index].grad.Close()
		}
		if pending[index].old != nil {
			pending[index].old.Close()
		}
	}
}

func (l *parameterLayout) captureValues() ([]byte, error) {
	data := make([]byte, 0, l.byteLength())
	for index, parameter := range l.params {
		value := parameter.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: parameter %q is closed", errs.ErrInvalidState, l.names[index])
		}
		raw, err := readFloatTensorBytes(value)
		if err != nil {
			return nil, fmt.Errorf("read parameter %q: %w", l.names[index], err)
		}
		if len(raw) != l.counts[index]*l.elementSize() {
			return nil, fmt.Errorf("%w: parameter %q has %d bytes, want %d", errs.ErrGradientShapeMismatch,
				l.names[index], len(raw), l.counts[index]*l.elementSize())
		}
		data = append(data, raw...)
	}
	return data, nil
}

func (l *parameterLayout) applyValues(data []byte) error {
	if len(data) != l.byteLength() {
		return fmt.Errorf("%w: parameter payload has %d bytes, want %d", errs.ErrGradientShapeMismatch, len(data), l.byteLength())
	}
	decoded := make([][]float64, len(l.params))
	offset := 0
	for index := range l.params {
		size := l.counts[index] * l.elementSize()
		values, err := decodeFloatBytes(l.dtype, data[offset:offset+size])
		if err != nil {
			return fmt.Errorf("decode parameter %q: %w", l.names[index], err)
		}
		decoded[index] = values
		offset += size
	}
	for index, parameter := range l.params {
		values := decoded[index]
		err := parameter.Update(func(current []float64) ([]float64, error) {
			if len(current) != len(values) {
				return nil, fmt.Errorf("%w: parameter %q has %d values, want %d", errs.ErrGradientShapeMismatch,
					l.names[index], len(current), len(values))
			}
			return append([]float64(nil), values...), nil
		})
		if err != nil {
			return fmt.Errorf("update parameter %q: %w", l.names[index], err)
		}
	}
	return nil
}

func readFloatTensorBytes(value *tensor.Tensor) ([]byte, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	switch metadata.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		data := make([]byte, len(values)*4)
		for index, item := range values {
			binary.LittleEndian.PutUint32(data[index*4:], math.Float32bits(item))
		}
		return data, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](value)
		if err != nil {
			return nil, err
		}
		data := make([]byte, len(values)*8)
		for index, item := range values {
			binary.LittleEndian.PutUint64(data[index*8:], math.Float64bits(item))
		}
		return data, nil
	default:
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, metadata.DType())
	}
}

func tensorFromFloatBytes(elementType dtype.DType, shape []int64, data []byte) (*tensor.Tensor, error) {
	result, err := tensor.NewTensor(elementType, shape...)
	if err != nil {
		return nil, err
	}
	switch elementType {
	case dtype.Float32:
		values := make([]float32, len(data)/4)
		for index := range values {
			values[index] = math.Float32frombits(binary.LittleEndian.Uint32(data[index*4:]))
		}
		if err := tensor.Write(result, values); err != nil {
			result.Close()
			return nil, err
		}
	case dtype.Float64:
		values := make([]float64, len(data)/8)
		for index := range values {
			values[index] = math.Float64frombits(binary.LittleEndian.Uint64(data[index*8:]))
		}
		if err := tensor.Write(result, values); err != nil {
			result.Close()
			return nil, err
		}
	default:
		result.Close()
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, elementType)
	}
	return result, nil
}

func decodeFloatBytes(elementType dtype.DType, data []byte) ([]float64, error) {
	switch elementType {
	case dtype.Float32:
		values := make([]float64, len(data)/4)
		for index := range values {
			values[index] = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[index*4:])))
		}
		return values, nil
	case dtype.Float64:
		values := make([]float64, len(data)/8)
		for index := range values {
			values[index] = math.Float64frombits(binary.LittleEndian.Uint64(data[index*8:]))
		}
		return values, nil
	default:
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, elementType)
	}
}

func scaleFloatBytes(data []byte, elementType dtype.DType, factor float64) {
	if factor == 1 {
		return
	}
	switch elementType {
	case dtype.Float32:
		for offset := 0; offset+4 <= len(data); offset += 4 {
			bits := binary.LittleEndian.Uint32(data[offset:])
			binary.LittleEndian.PutUint32(data[offset:], math.Float32bits(math.Float32frombits(bits)*float32(factor)))
		}
	case dtype.Float64:
		for offset := 0; offset+8 <= len(data); offset += 8 {
			bits := binary.LittleEndian.Uint64(data[offset:])
			binary.LittleEndian.PutUint64(data[offset:], math.Float64bits(math.Float64frombits(bits)*factor))
		}
	}
}
