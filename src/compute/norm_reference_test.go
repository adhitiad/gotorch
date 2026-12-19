package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// runNormReference mengeksekusi kernel normalisasi dengan epsilon eksplisit.
func runNormReference(t *testing.T, op string, dt dtype.DType, epsilon float64, inputs []Argument, out Argument) {
	t.Helper()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous, Epsilon: epsilon}
	call := Invocation{Inputs: inputs, Outputs: []Argument{out}}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, call); err != nil {
		t.Fatalf("Run %s: %v", op, err)
	}
}

// wantLayerNorm menghitung referensi independen rumus eager: mean, varian
// biased, inverse = 1/sqrt(var+eps), lalu gamma*normed+beta.
func wantLayerNorm(input []float64, rows, cols int, gamma, beta []float64, epsilon float64) []float64 {
	out := make([]float64, len(input))
	for row := 0; row < rows; row++ {
		start := row * cols
		var mean float64
		for column := 0; column < cols; column++ {
			mean += input[start+column]
		}
		mean /= float64(cols)
		var variance float64
		for column := 0; column < cols; column++ {
			difference := input[start+column] - mean
			variance += difference * difference
		}
		variance /= float64(cols)
		inverse := 1 / math.Sqrt(variance+epsilon)
		for column := 0; column < cols; column++ {
			index := start + column
			out[index] = gamma[column]*((input[index]-mean)*inverse) + beta[column]
		}
	}
	return out
}

func readAllFloats(t *testing.T, out Argument, dt dtype.DType, count int) []float64 {
	t.Helper()
	values := make([]float64, count)
	for i := 0; i < count; i++ {
		value, err := readFloat(out, int64(i), dt)
		if err != nil {
			t.Fatalf("readFloat %d: %v", i, err)
		}
		values[i] = value
	}
	return values
}

func closeEnough(got, want, abs, rel float64) bool {
	diff := math.Abs(got - want)
	scale := math.Max(math.Abs(got), math.Abs(want))
	return diff <= abs+rel*scale
}

func TestReferenceLayerNormParity(t *testing.T) {
	cases := []struct {
		name string
		dt   dtype.DType
		dims []int64
		eps  float64
		abs  float64
		rel  float64
	}{
		{"f64-rank2", dtype.Float64, []int64{2, 3}, 1e-5, 1e-12, 1e-12},
		{"f64-rank3", dtype.Float64, []int64{2, 2, 4}, 1e-3, 1e-12, 1e-12},
		{"f32-rank2", dtype.Float32, []int64{3, 5}, 1e-6, 1e-6, 1e-5},
		{"f64-rank1", dtype.Float64, []int64{4}, 1e-4, 1e-12, 1e-12},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cols := int(tc.dims[len(tc.dims)-1])
			count := 1
			for _, dim := range tc.dims {
				count *= int(dim)
			}
			rows := count / cols
			values := make([]float64, count)
			for i := range values {
				values[i] = 0.5*float64(i) - 1.5
			}
			gamma := make([]float64, cols)
			beta := make([]float64, cols)
			for i := 0; i < cols; i++ {
				gamma[i] = 0.25*float64(i) + 0.5
				beta[i] = -0.1 * float64(i)
			}
			x := fusedTestArg(t, tc.dt, tc.dims, values)
			g := fusedTestArg(t, tc.dt, []int64{int64(cols)}, gamma)
			b := fusedTestArg(t, tc.dt, []int64{int64(cols)}, beta)
			out := fusedTestOut(t, tc.dt, tc.dims)
			runNormReference(t, OpLayerNorm, tc.dt, tc.eps, []Argument{x, g, b}, out)
			got := readAllFloats(t, out, tc.dt, count)
			want := wantLayerNorm(values, rows, cols, gamma, beta, tc.eps)
			for i := range want {
				if !closeEnough(got[i], want[i], tc.abs, tc.rel) {
					t.Fatalf("index %d = %g, want %g", i, got[i], want[i])
				}
			}
		})
	}
}

func TestReferenceFusedLayerNormMatMulMatchesUnfused(t *testing.T) {
	shapes := [][3]int{{2, 3, 2}, {1, 4, 3}, {3, 2, 1}, {4, 5, 3}}
	epsilons := []float64{1e-5, 1e-3}
	for _, dt := range []dtype.DType{dtype.Float64, dtype.Float32} {
		for _, shape := range shapes {
			for _, epsilon := range epsilons {
				rows, features, cols := shape[0], shape[1], shape[2]
				xValues := make([]float64, rows*features)
				for i := range xValues {
					xValues[i] = 0.3*float64(i) - 1
				}
				gamma := make([]float64, features)
				beta := make([]float64, features)
				for i := 0; i < features; i++ {
					gamma[i] = 0.1*float64(i) + 0.5
					beta[i] = -0.2 * float64(i)
				}
				wValues := make([]float64, features*cols)
				for i := range wValues {
					wValues[i] = 0.05*float64(i) - 0.4
				}
				x := fusedTestArg(t, dt, []int64{int64(rows), int64(features)}, xValues)
				g := fusedTestArg(t, dt, []int64{int64(features)}, gamma)
				b := fusedTestArg(t, dt, []int64{int64(features)}, beta)
				w := fusedTestArg(t, dt, []int64{int64(features), int64(cols)}, wValues)
				fusedOut := fusedTestOut(t, dt, []int64{int64(rows), int64(cols)})
				runNormReference(t, OpFusedLayerNormMatMul, dt, epsilon, []Argument{x, g, b, w}, fusedOut)

				normOut := fusedTestOut(t, dt, []int64{int64(rows), int64(features)})
				runNormReference(t, OpLayerNorm, dt, epsilon, []Argument{x, g, b}, normOut)
				mmOut := fusedTestOut(t, dt, []int64{int64(rows), int64(cols)})
				runFusedReference(t, OpMatMul, dt, []Argument{normOut, w}, mmOut)

				fusedValues := readAllFloats(t, fusedOut, dt, rows*cols)
				unfusedValues := readAllFloats(t, mmOut, dt, rows*cols)
				tolerance, ok := DefaultTolerance(OpFusedLayerNormMatMul, dt)
				if !ok {
					t.Fatalf("no tolerance for %s/%s", OpFusedLayerNormMatMul, dt)
				}
				for i := range unfusedValues {
					if !tolerance.Close(fusedValues[i], unfusedValues[i]) {
						t.Fatalf("dt=%s shape=%v eps=%g index %d: fused %g != unfused %g", dt, shape, epsilon, i, fusedValues[i], unfusedValues[i])
					}
				}
			}
		}
	}
}

func TestReferenceNormSupportsRejects(t *testing.T) {
	backend := NewReferenceCPUBackend()
	f64 := dtype.Float64
	x := fusedTestArg(t, f64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	gamma := fusedTestArg(t, f64, []int64{3}, []float64{1, 1, 1})
	beta := fusedTestArg(t, f64, []int64{3}, []float64{0, 0, 0})
	weight := fusedTestArg(t, f64, []int64{3, 2}, []float64{1, 0, 0, 1, 1, 1})
	normOut := fusedTestOut(t, f64, []int64{2, 3})
	mmOut := fusedTestOut(t, f64, []int64{2, 2})

	fusedSpec := func(epsilon float64) KernelSpec {
		return KernelSpec{Operation: OpFusedLayerNormMatMul, DType: f64, Layout: tensor.LayoutContiguous, Epsilon: epsilon}
	}
	valid := Invocation{Inputs: []Argument{x, gamma, beta, weight}, Outputs: []Argument{mmOut}}
	if !backend.Supports(fusedSpec(1e-5), valid) {
		t.Fatal("valid fused_layer_norm_matmul should be supported")
	}
	for _, epsilon := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		if backend.Supports(fusedSpec(epsilon), valid) {
			t.Fatalf("epsilon %g should be rejected", epsilon)
		}
	}
	gammaBad := fusedTestArg(t, f64, []int64{2}, []float64{1, 1})
	if backend.Supports(fusedSpec(1e-5), Invocation{Inputs: []Argument{x, gammaBad, beta, weight}, Outputs: []Argument{mmOut}}) {
		t.Fatal("feature-mismatched gamma should be rejected")
	}
	weightBad := fusedTestArg(t, f64, []int64{4, 2}, []float64{1, 0, 0, 1, 1, 1, 0, 1})
	if backend.Supports(fusedSpec(1e-5), Invocation{Inputs: []Argument{x, gamma, beta, weightBad}, Outputs: []Argument{mmOut}}) {
		t.Fatal("feature-mismatched weight should be rejected")
	}
	xRank3 := fusedTestArg(t, f64, []int64{2, 3, 2}, make([]float64, 12))
	w2 := fusedTestArg(t, f64, []int64{2, 2}, []float64{1, 0, 0, 1})
	mmOutRank3 := fusedTestOut(t, f64, []int64{2, 3, 2})
	gamma2 := fusedTestArg(t, f64, []int64{2}, []float64{1, 1})
	beta2 := fusedTestArg(t, f64, []int64{2}, []float64{0, 0})
	if backend.Supports(fusedSpec(1e-5), Invocation{Inputs: []Argument{xRank3, gamma2, beta2, w2}, Outputs: []Argument{mmOutRank3}}) {
		t.Fatal("rank-3 input should be rejected by the fused kernel")
	}
	gamma32 := fusedTestArg(t, dtype.Float32, []int64{3}, []float64{1, 1, 1})
	if backend.Supports(fusedSpec(1e-5), Invocation{Inputs: []Argument{x, gamma32, beta, weight}, Outputs: []Argument{mmOut}}) {
		t.Fatal("dtype-mismatched gamma should be rejected")
	}

	normSpec := KernelSpec{Operation: OpLayerNorm, DType: f64, Layout: tensor.LayoutContiguous, Epsilon: 1e-5}
	if !backend.Supports(normSpec, Invocation{Inputs: []Argument{x, gamma, beta}, Outputs: []Argument{normOut}}) {
		t.Fatal("valid layer_norm should be supported")
	}
	normSpec.Epsilon = 0
	if backend.Supports(normSpec, Invocation{Inputs: []Argument{x, gamma, beta}, Outputs: []Argument{normOut}}) {
		t.Fatal("layer_norm epsilon 0 should be rejected")
	}
}

// BenchmarkReferenceLayerNormMatMul membandingkan satu dispatch fused dengan
// dua dispatch terpisah (layer_norm lalu matmul) pada bentuk dan dtype yang
// sama. Reproduksi:
// go test -run '^$' -bench 'BenchmarkReferenceLayerNormMatMul' -benchmem ./src/compute/
func BenchmarkReferenceLayerNormMatMul(b *testing.B) {
	rows, features, cols := 64, 128, 64
	epsilon := 1e-5
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	dt := dtype.Float64
	x := fusedTestArg(b, dt, []int64{int64(rows), int64(features)}, make([]float64, rows*features))
	gamma := fusedTestArg(b, dt, []int64{int64(features)}, make([]float64, features))
	beta := fusedTestArg(b, dt, []int64{int64(features)}, make([]float64, features))
	weight := fusedTestArg(b, dt, []int64{int64(features), int64(cols)}, make([]float64, features*cols))
	normOut := fusedTestOut(b, dt, []int64{int64(rows), int64(features)})
	mmOut := fusedTestOut(b, dt, []int64{int64(rows), int64(cols)})
	fusedSpec := KernelSpec{Operation: OpFusedLayerNormMatMul, DType: dt, Layout: tensor.LayoutContiguous, Epsilon: epsilon}
	fusedCall := Invocation{Inputs: []Argument{x, gamma, beta, weight}, Outputs: []Argument{mmOut}}
	normSpec := KernelSpec{Operation: OpLayerNorm, DType: dt, Layout: tensor.LayoutContiguous, Epsilon: epsilon}
	normCall := Invocation{Inputs: []Argument{x, gamma, beta}, Outputs: []Argument{normOut}}
	mmSpec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
	mmCall := Invocation{Inputs: []Argument{normOut, weight}, Outputs: []Argument{mmOut}}
	b.ReportAllocs()
	b.Run("fused", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if err := backend.Execute(ctx, fusedSpec, fusedCall); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("unfused", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if err := backend.Execute(ctx, normSpec, normCall); err != nil {
				b.Fatal(err)
			}
			if err := backend.Execute(ctx, mmSpec, mmCall); err != nil {
				b.Fatal(err)
			}
		}
	})
}
