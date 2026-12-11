//go:build gotorch_blas && (linux || windows)

package compute

import (
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LAPACKDense adalah adapter LAPACK opsional untuk operasi dense yang sudah
// punya padanan di src/linalg. Library dimuat eksplisit dari path yang diberikan
// (tidak pernah dicari implisit) dan memakai konvensi LP64 gfortran (integer
// int32, symbol underscore). Hanya Solve, Cholesky dan LeastSquares yang
// didukung; SVD, eigen, dan QR tetap memakai implementasi Pure Go.
type LAPACKDense struct {
	mu     sync.RWMutex
	api    *openBLASAPI
	closed bool
}

// NewOpenBLASLAPACK memuat library OpenBLAS dan mengikat rutin LAPACK yang
// dibutuhkan. Library tanpa rutin LAPACK ditolak dengan
// errs.ErrUnsupportedOperation, bukan fallback diam-diam.
func NewOpenBLASLAPACK(config OpenBLASConfig) (*LAPACKDense, error) {
	if strings.TrimSpace(config.LibraryPath) == "" {
		return nil, fmt.Errorf("%w: OpenBLAS library path is required", errs.ErrInvalidArgument)
	}
	api, err := loadOpenBLAS(config.LibraryPath)
	if err != nil {
		return nil, fmt.Errorf("load OpenBLAS %q: %w", config.LibraryPath, err)
	}
	if api.sgesv == nil || api.dgesv == nil || api.spotrf == nil || api.dpotrf == nil || api.sgels == nil || api.dgels == nil {
		if api.close != nil {
			_ = api.close()
		}
		return nil, fmt.Errorf("%w: OpenBLAS does not export the required LAPACK routines (sgesv_, dgesv_, spotrf_, dpotrf_, sgels_, dgels_)", errs.ErrUnsupportedOperation)
	}
	return &LAPACKDense{api: api}, nil
}

// Close melepas handle library. Panggilan LAPACK yang sedang berjalan harus
// selesai sebelum Close; mu RWMutex menjamin hal itu.
func (l *LAPACKDense) Close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	if l.api != nil && l.api.close != nil {
		return l.api.close()
	}
	return nil
}

func (l *LAPACKDense) begin() (*openBLASAPI, func(), error) {
	if l == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	l.mu.RLock()
	if l.closed {
		l.mu.RUnlock()
		return nil, nil, errs.ErrInvalidState
	}
	return l.api, l.mu.RUnlock, nil
}

func readLAPACKNumbers(t *tensor.Tensor) ([]float64, dtype.DType, []int64, error) {
	if t == nil {
		return nil, dtype.Invalid, nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out, meta.DType(), dims, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		return values, meta.DType(), dims, nil
	default:
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: LAPACK adapter supports float32/float64, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
}

func lapackTensor(dt dtype.DType, values []float64, dims ...int64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return tensor.From(out, dims...)
	case dtype.Float64:
		return tensor.From(values, dims...)
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

func lapackRelativeTolerance(dt dtype.DType) float64 {
	if dt == dtype.Float32 {
		return 1e-6
	}
	return 1e-12
}

func lapackMaxAbs(values []float64) float64 {
	scale := 0.0
	for _, v := range values {
		if av := math.Abs(v); av > scale {
			scale = av
		}
	}
	return scale
}

func ensureFiniteLAPACK(values []float64, name string) error {
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: %s contains a non-finite value at index %d", errs.ErrInvalidArgument, name, i)
		}
	}
	return nil
}

func checkLAPACKDimensions(dims ...int64) error {
	for _, dim := range dims {
		if dim < 0 || dim > math.MaxInt32 {
			return fmt.Errorf("%w: LAPACK dimension %d is out of range", errs.ErrShapeOverflow, dim)
		}
	}
	return nil
}

// checkLAPACKStagedProduct memvalidasi produk dua dimensi sebelum dipakai
// sebagai ukuran alokasi workspace: overflow int64 -> ErrShapeOverflow;
// produk di atas ambang staging bersama (stagedMaxElements) ->
// ErrResourceExhausted. Tanpa ini, dimensi kecil yang nyata dapat
// mengamplifikasi menjadi alokasi multi-terabyte fatal (bug hunt CP-2).
func checkLAPACKStagedProduct(a, b int64, what string) error {
	if a < 0 || b < 0 {
		return fmt.Errorf("%w: %s dimensions %d x %d must not be negative", errs.ErrShapeOverflow, what, a, b)
	}
	if b > 0 && a > math.MaxInt64/b {
		return fmt.Errorf("%w: %s element count %d x %d overflows int64", errs.ErrShapeOverflow, what, a, b)
	}
	if a > 0 && b > stagedMaxElements/a {
		return fmt.Errorf("%w: %s element count %d x %d exceeds staging limit %d", errs.ErrResourceExhausted, what, a, b, stagedMaxElements)
	}
	return nil
}

func checkLAPACKInfo(routine string, info int32) error {
	switch {
	case info == 0:
		return nil
	case info < 0:
		return fmt.Errorf("%w: %s argument %d is invalid", errs.ErrInvalidArgument, routine, -info)
	default:
		return fmt.Errorf("%w: %s failed with info=%d", errs.ErrInvalidState, routine, info)
	}
}

func toColumnMajor(row []float64, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			out[j*rows+i] = row[i*cols+j]
		}
	}
	return out
}

func fromColumnMajor(col []float64, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			out[i*cols+j] = col[j*rows+i]
		}
	}
	return out
}

func float32Values(values []float64) []float32 {
	out := make([]float32, len(values))
	for i, v := range values {
		out[i] = float32(v)
	}
	return out
}

func float64Values(values []float32) []float64 {
	out := make([]float64, len(values))
	for i, v := range values {
		out[i] = float64(v)
	}
	return out
}
