package linalg

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// readAsFloat64 membaca tensor linalg sebagai []float64 beserta dimensinya.
func readAsFloat64(t *testing.T, x *tensor.Tensor) ([]float64, []int64) {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Float32:
		v, err := tensor.Read[float32](x)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(v))
		for i, item := range v {
			out[i] = float64(item)
		}
		return out, dims
	case dtype.Float64:
		v, err := tensor.Read[float64](x)
		if err != nil {
			t.Fatal(err)
		}
		return v, dims
	default:
		t.Fatalf("unexpected dtype %s", meta.DType())
		return nil, nil
	}
}

// denseMatMul mengalikan matriks row-major m x k dengan k x n.
func denseMatMul(a []float64, m, k int, b []float64, n int) []float64 {
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for kk := 0; kk < k; kk++ {
			aik := a[i*k+kk]
			for j := 0; j < n; j++ {
				out[i*n+j] += aik * b[kk*n+j]
			}
		}
	}
	return out
}

// denseDiagScale mengalikan U (m x k) dengan diag(s) di kanan.
func denseDiagScale(u []float64, m, k int, s []float64) []float64 {
	out := make([]float64, len(u))
	for i := 0; i < m; i++ {
		for j := 0; j < k; j++ {
			out[i*k+j] = u[i*k+j] * s[j]
		}
	}
	return out
}

// relativeError menghitung ||got-want|| / ||want|| (atau ||got-want|| bila want nol).
func relativeError(got, want []float64) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	var diff2, ref2 float64
	for i := range want {
		d := got[i] - want[i]
		diff2 += d * d
		ref2 += want[i] * want[i]
	}
	if ref2 == 0 {
		return math.Sqrt(diff2)
	}
	return math.Sqrt(diff2) / math.Sqrt(ref2)
}

// maxDiff menghitung selisih absolut terbesar.
func maxDiff(got, want []float64) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	worst := 0.0
	for i := range want {
		if d := math.Abs(got[i] - want[i]); d > worst {
			worst = d
		}
	}
	return worst
}

// identityDense membangun matriks identitas n x n.
func identityDense(n int) []float64 {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		out[i*n+i] = 1
	}
	return out
}

func requireRelative(t *testing.T, name string, got, want []float64, tolerance float64) {
	t.Helper()
	if err := relativeError(got, want); err > tolerance {
		t.Fatalf("%s relative error = %g, want <= %g", name, err, tolerance)
	}
}

func requireMaxDiff(t *testing.T, name string, got, want []float64, tolerance float64) {
	t.Helper()
	if diff := maxDiff(got, want); diff > tolerance {
		t.Fatalf("%s max diff = %g, want <= %g", name, diff, tolerance)
	}
}

// hilbertDense membangun matriks Hilbert n x n (simetris, positif definit,
// sangat ill-conditioned) sebagai fixture numerik.
func hilbertDense(n int) []float64 {
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			out[i*n+j] = 1 / float64(i+j+1)
		}
	}
	return out
}
