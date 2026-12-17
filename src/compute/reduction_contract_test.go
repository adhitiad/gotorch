package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// naiveReduceAxes menghitung reduksi axes secara independen (akumulasi
// float64, urutan row-major) untuk dibandingkan dengan kernel.
func naiveReduceAxes(dims []int64, values []float64, axes []int, keepDims, mean bool) []float64 {
	axisSet := make(map[int]bool, len(axes))
	for _, ax := range axes {
		axisSet[ax] = true
	}
	if len(axes) == 0 {
		for ax := range dims {
			axisSet[ax] = true
		}
	}
	var outDims []int64
	for ax, d := range dims {
		if axisSet[ax] {
			if keepDims {
				outDims = append(outDims, 1)
			}
			continue
		}
		outDims = append(outDims, d)
	}
	outNumel := int64(1)
	for _, d := range outDims {
		outNumel *= d
	}
	out := make([]float64, outNumel)
	counts := make([]int64, outNumel)
	coords := make([]int64, len(dims))
	for flat, v := range values {
		rem := int64(flat)
		for ax := len(dims) - 1; ax >= 0; ax-- {
			coords[ax] = rem % dims[ax]
			rem /= dims[ax]
		}
		outIdx := int64(0)
		for ax := 0; ax < len(dims); ax++ {
			if axisSet[ax] {
				continue
			}
			outIdx = outIdx*dims[ax] + coords[ax]
		}
		out[outIdx] += v
		counts[outIdx]++
	}
	if mean {
		for i := range out {
			if counts[i] == 0 {
				continue
			}
			out[i] /= float64(counts[i])
		}
	}
	return out
}

// TestReductionAxesDifferential membandingkan sum_axes/mean_axes dengan
// implementasi naive independen untuk kombinasi axes dan keep_dims.
func TestReductionAxesDifferential(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	dims := []int64{2, 3, 4}
	values := make([]float64, 24)
	for i := range values {
		values[i] = math.Sin(float64(i)*0.3) * float64(i+1)
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpSumAxes, OpMeanAxes} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, axes := range [][]int{{0}, {1}, {2}, {0, 2}, {}} {
				for _, keep := range []bool{false, true} {
					got := outputArgDT(t, dt, reducedDimsForTest(dims, axes, keep)...)
					in := floatArgDT(t, dt, values, dims...)
					spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous, Axes: axes, KeepDims: keep}
					if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{got}}); err != nil {
						t.Fatalf("%s axes=%v keep=%v dt=%s: %v", op, axes, keep, dt, err)
					}
					want := naiveReduceAxes(dims, values, axes, keep, op == OpMeanAxes)
					for i := range want {
						g, err := readFloat(got, int64(i), dt)
						if err != nil {
							t.Fatal(err)
						}
						if !tol.Close(g, want[i]) {
							t.Fatalf("%s axes=%v keep=%v dt=%s idx=%d got=%g want=%g", op, axes, keep, dt, i, g, want[i])
						}
					}
				}
			}
		}
	}
}

// reducedDimsForTest mencerminkan reduceAxesShape untuk menyiapkan output tes.
func reducedDimsForTest(dims []int64, axes []int, keep bool) []int64 {
	axisSet := make(map[int]bool, len(axes))
	for _, ax := range axes {
		axisSet[ax] = true
	}
	if len(axes) == 0 {
		for ax := range dims {
			axisSet[ax] = true
		}
	}
	var out []int64
	for ax, d := range dims {
		if axisSet[ax] {
			if keep {
				out = append(out, 1)
			}
			continue
		}
		out = append(out, d)
	}
	return out
}

// TestFullReductionDifferential membandingkan sum/mean penuh dengan naive
// untuk ukuran batas SIMD dan tail, termasuk nilai bercampur magnitudo.
func TestFullReductionDifferential(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpSum, OpMean} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, n := range []int64{1, 31, 32, 33, 127, 1024} {
				vals := make([]float64, n)
				for i := range vals {
					vals[i] = math.Sin(float64(i)*0.1) * math.Pow10(int(i%5)-2)
				}
				in := floatArgDT(t, dt, vals, n)
				out := outputArgDT(t, dt)
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
					t.Fatalf("%s n=%d dt=%s: %v", op, n, dt, err)
				}
				var want float64
				for _, v := range vals {
					want += v
				}
				if op == OpMean {
					want /= float64(n)
				}
				got, err := readFloat(out, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(got, want) {
					t.Fatalf("%s n=%d dt=%s got=%g want=%g", op, n, dt, got, want)
				}
			}
		}
	}
}
