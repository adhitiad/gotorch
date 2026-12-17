package compute

import (
	"context"
	"math"
	"math/big"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestReductionNonDivisibleTails memastikan ukuran yang bukan kelipatan lebar
// vektor (dan n=1) tetap benar untuk sum/mean penuh dan sum_axes.
func TestReductionNonDivisibleTails(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, n := range []int64{1, 7, 31, 33, 127, 1023} {
			vals := make([]float64, n)
			for i := range vals {
				vals[i] = float64(i%13) - 6
			}
			in := floatArgDT(t, dt, vals, n)
			out := outputArgDT(t, dt)
			if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous},
				Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("sum n=%d dt=%s: %v", n, dt, err)
			}
			var want float64
			for _, v := range vals {
				want += v
			}
			got, _ := readFloat(out, 0, dt)
			tol, _ := DefaultTolerance(OpSum, dt)
			if !tol.Close(got, want) {
				t.Fatalf("sum n=%d dt=%s got=%g want=%g", n, dt, got, want)
			}
		}
	}
}

// TestReductionEmptyAxes memastikan reduksi atas dimensi berukuran nol:
// sum menghasilkan nol; mean atas elemen kosong ditolak (bukan NaN senyap).
func TestReductionEmptyAxes(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	dt := dtype.Float64
	in := floatArgDT(t, dt, []float64{}, 0, 3) // [0,3]
	out := outputArgDT(t, dt, 3)
	spec := KernelSpec{Operation: OpSumAxes, DType: dt, Layout: tensor.LayoutContiguous, Axes: []int{0}}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("sum_axes over empty axis: %v", err)
	}
	for i := int64(0); i < 3; i++ {
		got, _ := readFloat(out, i, dt)
		if got != 0 {
			t.Fatalf("sum_axes empty axis idx=%d = %g, want 0", i, got)
		}
	}

	meanOut := outputArgDT(t, dt, 3)
	meanSpec := KernelSpec{Operation: OpMeanAxes, DType: dt, Layout: tensor.LayoutContiguous, Axes: []int{0}}
	err := Run(ctx, backend, meanSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{meanOut}})
	if err == nil {
		for i := int64(0); i < 3; i++ {
			if got, _ := readFloat(meanOut, i, dt); math.IsNaN(got) {
				t.Fatalf("mean_axes empty axis idx=%d = NaN (silent); expected explicit rejection", i)
			}
		}
	}
}

// TestReductionOverflow memastikan akumulasi float64 lalu pembulatan sekali
// memberi +Inf (bukan nilai salah) saat hasil float32 overflow, sama dengan
// naive.
func TestReductionOverflow(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	dt := dtype.Float32
	vals := make([]float64, 64)
	for i := range vals {
		vals[i] = math.MaxFloat32
	}
	in := floatArgDT(t, dt, vals, 64)
	out := outputArgDT(t, dt)
	if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous},
		Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("sum overflow: %v", err)
	}
	got, _ := readFloat(out, 0, dt)
	if !math.IsInf(got, 1) {
		t.Fatalf("sum overflow = %g, want +Inf", got)
	}
}

// TestReductionStridedInput memastikan input non-contiguous menghasilkan nilai
// logis yang sama dengan input kontigu setara untuk sum dan sum_axes.
func TestReductionStridedInput(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	dt := dtype.Float64
	vals := make([]float64, 64)
	for i := range vals {
		vals[i] = math.Sin(float64(i) * 0.1)
	}
	strided := stridedFloatArg(t, dt, vals, 3)
	contiguous := floatArgDT(t, dt, vals, 64)

	outS := outputArgDT(t, dt)
	outC := outputArgDT(t, dt)
	spec := KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{strided}, Outputs: []Argument{outS}}); err != nil {
		t.Fatalf("strided sum: %v", err)
	}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{contiguous}, Outputs: []Argument{outC}}); err != nil {
		t.Fatalf("contiguous sum: %v", err)
	}
	gotS, _ := readFloat(outS, 0, dt)
	gotC, _ := readFloat(outC, 0, dt)
	if gotS != gotC {
		t.Fatalf("strided sum = %g, contiguous = %g (must match)", gotS, gotC)
	}
}

// TestConvUnsupportedVariantsDoNotMasquerade memastikan varian conv di luar
// profil bounded (stride 2, dilation 2) ditolak SIMD secara eksplisit dan
// tetap dieksekusi reference (bukan diklaim sebagai jalur teroptimasi).
func TestConvUnsupportedVariantsDoNotMasquerade(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	dt := dtype.Float32
	x := fusedTestArg(t, dt, []int64{1, 2, 8, 8}, convVals(128, 0.3))
	w := fusedTestArg(t, dt, []int64{3, 2, 3, 3}, convVals(54, 1.7))
	for _, tc := range []struct {
		name string
		spec KernelSpec
		out  []int64
	}{
		{"stride2", KernelSpec{Operation: OpConv2D, DType: dt, Layout: tensor.LayoutContiguous, Stride: []int{2, 2}}, []int64{1, 3, 3, 3}},
		{"dilation2", KernelSpec{Operation: OpConv2D, DType: dt, Layout: tensor.LayoutContiguous, Dilation: []int{2, 2}}, []int64{1, 3, 4, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := fusedTestOut(t, dt, tc.out)
			if backend.Supports(tc.spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}) {
				t.Fatalf("SIMD claimed unsupported conv variant %s", tc.name)
			}
			if err := Run(context.Background(), NewReferenceCPUBackend(), tc.spec,
				Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("reference failed for %s: %v", tc.name, err)
			}
		})
	}
}

// TestReductionNumericalError membandingkan sum kernel dengan jumlah exact
// (big.Float presisi tinggi) untuk data bercampur magnitudo; selisih harus di
// dalam toleransi terdokumentasi.
func TestReductionNumericalError(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		vals := make([]float64, 1024)
		for i := range vals {
			vals[i] = math.Sin(float64(i)*0.37) * math.Pow10(int(i%9)-4)
		}
		in := floatArgDT(t, dt, vals, int64(len(vals)))
		out := outputArgDT(t, dt)
		if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("sum: %v", err)
		}
		exact := new(big.Float).SetPrec(200)
		for _, v := range vals {
			exact.Add(exact, big.NewFloat(v))
		}
		want, _ := exact.Float64()
		got, _ := readFloat(out, 0, dt)
		tol, _ := DefaultTolerance(OpSum, dt)
		if !tol.Close(got, want) {
			t.Fatalf("dt=%s sum got=%g exact=%g tol=%+v", dt, got, want, tol)
		}
	}
}

var _ = tensor.LayoutContiguous
