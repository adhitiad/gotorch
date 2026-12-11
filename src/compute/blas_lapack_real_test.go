//go:build gotorch_blas && (linux || windows)

package compute

import (
	"errors"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

func realLAPACK(t *testing.T) *LAPACKDense {
	t.Helper()
	path := strings.TrimSpace(os.Getenv("GOTORCH_OPENBLAS_LIBRARY"))
	if path == "" {
		t.Skip("GOTORCH_OPENBLAS_LIBRARY is not set; real LAPACK differential test skipped")
	}
	adapter, err := NewOpenBLASLAPACK(OpenBLASConfig{LibraryPath: path})
	if err != nil {
		t.Fatalf("load LAPACK from %q: %v", path, err)
	}
	t.Cleanup(func() {
		if err := adapter.Close(); err != nil {
			t.Errorf("close LAPACK: %v", err)
		}
	})
	return adapter
}

func lapackFixture(t *testing.T, dt dtype.DType, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	var (
		out *tensor.Tensor
		err error
	)
	if dt == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		out, err = tensor.From(converted, dims...)
	} else {
		out, err = tensor.From(values, dims...)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = out.Close() })
	return out
}

func lapackValues(t *testing.T, x *tensor.Tensor) []float64 {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() == dtype.Float32 {
		values, err := tensor.Read[float32](x)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out
	}
	values, err := tensor.Read[float64](x)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func compareLAPACK(t *testing.T, name string, got, want []float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(got[i] - want[i])
		limit := tolerance * math.Max(1, math.Abs(want[i]))
		if diff > limit {
			t.Fatalf("%s[%d]: LAPACK=%g PureGo=%g diff=%g", name, i, got[i], want[i], diff)
		}
	}
}

func TestOpenBLASLAPACKRealDifferential(t *testing.T) {
	adapter := realLAPACK(t)
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		tolerance := 1e-10
		if dt == dtype.Float32 {
			tolerance = 1e-4
		}
		t.Run(dt.String()+"/solve", func(t *testing.T) {
			a := lapackFixture(t, dt, []float64{3, 1, 1, 2}, 2, 2)
			b := lapackFixture(t, dt, []float64{9, 8}, 2)
			got, err := adapter.Solve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Close()
			want, err := linalg.Solve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Close()
			compareLAPACK(t, "solve", lapackValues(t, got), lapackValues(t, want), tolerance)
			if values := lapackValues(t, got); math.Abs(values[0]-2) > tolerance || math.Abs(values[1]-3) > tolerance {
				t.Fatalf("solve = %v, want [2 3]", values)
			}
		})
		t.Run(dt.String()+"/solve_matrix_rhs", func(t *testing.T) {
			a := lapackFixture(t, dt, []float64{3, 1, 1, 2}, 2, 2)
			b := lapackFixture(t, dt, []float64{9, 1, 8, 2}, 2, 2)
			got, err := adapter.Solve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Close()
			want, err := linalg.Solve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Close()
			compareLAPACK(t, "solve matrix rhs", lapackValues(t, got), lapackValues(t, want), tolerance)
		})
		t.Run(dt.String()+"/cholesky", func(t *testing.T) {
			a := lapackFixture(t, dt, []float64{4, 2, 2, 3}, 2, 2)
			got, err := adapter.Cholesky(a)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Close()
			want, err := linalg.Cholesky(a)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Close()
			compareLAPACK(t, "cholesky", lapackValues(t, got), lapackValues(t, want), tolerance)
		})
		t.Run(dt.String()+"/least_squares", func(t *testing.T) {
			a := lapackFixture(t, dt, []float64{1, 0, 1, 1, 1, 2, 1, 3}, 4, 2)
			b := lapackFixture(t, dt, []float64{1, 2.5, 1.5, 3.2}, 4)
			got, err := adapter.LeastSquares(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Close()
			want, err := linalg.LeastSquares(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Close()
			compareLAPACK(t, "least squares", lapackValues(t, got), lapackValues(t, want), tolerance)
		})
		t.Run(dt.String()+"/least_squares_underdetermined", func(t *testing.T) {
			// Full row rank 2x3: xGELS mengembalikan solusi minimum-norm.
			a := lapackFixture(t, dt, []float64{1, 0, 0, 0, 1, 0}, 2, 3)
			b := lapackFixture(t, dt, []float64{1, 2}, 2)
			got, err := adapter.LeastSquares(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Close()
			want, err := linalg.LeastSquares(a, b)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Close()
			compareLAPACK(t, "minimum norm", lapackValues(t, got), lapackValues(t, want), tolerance)
		})
	}
}

func TestOpenBLASLAPACKErrors(t *testing.T) {
	adapter := realLAPACK(t)
	singular := lapackFixture(t, dtype.Float64, []float64{1, 2, 2, 4}, 2, 2)
	rhs := lapackFixture(t, dtype.Float64, []float64{1, 2}, 2)
	if _, err := adapter.Solve(singular, rhs); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("singular solve = %v, want ErrInvalidState", err)
	}
	// xGELS membutuhkan full rank; Pure Go memakai SVD minimum-norm, jadi
	// perbedaan ini bagian dari kontrak adapter.
	rankDeficient := lapackFixture(t, dtype.Float64, []float64{1, 1, 1, 1, 1, 1}, 3, 2)
	rankRHS := lapackFixture(t, dtype.Float64, []float64{2, 2, 2}, 3)
	if _, err := adapter.LeastSquares(rankDeficient, rankRHS); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("rank-deficient least squares = %v, want ErrInvalidState", err)
	}
	notPositiveDefinite := lapackFixture(t, dtype.Float64, []float64{1, 2, 2, 1}, 2, 2)
	if _, err := adapter.Cholesky(notPositiveDefinite); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("non-PD cholesky = %v, want ErrInvalidState", err)
	}
	asymmetric := lapackFixture(t, dtype.Float64, []float64{1, 2, 3, 4}, 2, 2)
	if _, err := adapter.Cholesky(asymmetric); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("asymmetric cholesky = %v, want ErrInvalidArgument", err)
	}
}

func TestOpenBLASLAPACKUnavailableWithoutLibrary(t *testing.T) {
	if _, err := NewOpenBLASLAPACK(OpenBLASConfig{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty library path = %v, want ErrInvalidArgument", err)
	}
}

// Bug hunt CP-2 (compute): least squares dengan produk workspace raksasa
// dari input kecil yang nyata (A [1,100000], B [1,100000]) harus ditolak
// ErrResourceExhausted sebelum alokasi fatal apa pun.
func TestBughuntLeastSquaresHugeProductRejected(t *testing.T) {
	adapter := realLAPACK(t)
	const n = 100000
	ones := make([]float64, n)
	for i := range ones {
		ones[i] = 1
	}
	a := lapackFixture(t, dtype.Float64, ones, 1, n)
	b := lapackFixture(t, dtype.Float64, ones, 1, n)
	_, err := adapter.LeastSquares(a, b)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("huge least squares product err=%v, want ErrResourceExhausted", err)
	}
}
