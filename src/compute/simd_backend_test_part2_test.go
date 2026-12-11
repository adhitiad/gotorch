package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSIMDBackendDifferentialBoundaries(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	sizes := []int{32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 1024}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, n := range sizes {
				aVals := make([]float64, n)
				bVals := make([]float64, n)
				for i := 0; i < n; i++ {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
					bVals[i] = math.Cos(float64(i)*0.02)*float64(i%5+1) + 0.5
				}
				a := typedFloatArg(t, dt, aVals)
				gotOut := typedFloatOutput(t, dt, n)
				wantOut := typedFloatOutput(t, dt, n)
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				var call, refCall Invocation
				if op == OpNeg || op == OpReLU || op == OpExp || op == OpLog {
					call = Invocation{Inputs: []Argument{a}, Outputs: []Argument{gotOut}}
					refCall = Invocation{Inputs: []Argument{a}, Outputs: []Argument{wantOut}}
				} else {
					b := typedFloatArg(t, dt, bVals)
					call = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{gotOut}}
					refCall = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{wantOut}}
				}
				if err := Run(context.Background(), backend, spec, call); err != nil {
					t.Fatalf("simd run op=%s dt=%s n=%d: %v", op, dt, n, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref run op=%s dt=%s n=%d: %v", op, dt, n, err)
				}
				for i := 0; i < n; i++ {
					got, err := readFloat(gotOut, int64(i), dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(wantOut, int64(i), dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tol.Close(got, want) {
						t.Fatalf("op=%s dt=%s n=%d idx=%d got=%g want=%g tol=%+v", op, dt, n, i, got, want, tol)
					}
				}
			}
		}
		for _, op := range []string{OpSum, OpMean} {
			tol, ok := DefaultTolerance(op, dt)
			if !ok {
				t.Fatalf("missing tolerance for %s/%s", op, dt)
			}
			for _, n := range sizes {
				aVals := make([]float64, n)
				for i := 0; i < n; i++ {
					aVals[i] = math.Sin(float64(i)*0.01) * float64(i%7+1)
				}
				a := typedFloatArg(t, dt, aVals)
				gotOut := typedFloatScalarOutput(t, dt)
				wantOut := typedFloatScalarOutput(t, dt)
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{gotOut}}
				refCall := Invocation{Inputs: []Argument{a}, Outputs: []Argument{wantOut}}
				if err := Run(context.Background(), backend, spec, call); err != nil {
					t.Fatalf("simd run op=%s dt=%s n=%d: %v", op, dt, n, err)
				}
				if err := Run(context.Background(), ref, spec, refCall); err != nil {
					t.Fatalf("ref run op=%s dt=%s n=%d: %v", op, dt, n, err)
				}
				got, err := readFloat(gotOut, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				want, err := readFloat(wantOut, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(got, want) {
					t.Fatalf("op=%s dt=%s n=%d got=%g want=%g tol=%+v", op, dt, n, got, want, tol)
				}
			}
		}
	}
}

func FuzzSIMDBinaryDifferential(f *testing.F) {
	f.Add(uint8(0), uint16(32), int64(1), int64(2))
	f.Add(uint8(1), uint16(33), int64(-3), int64(4))
	f.Add(uint8(2), uint16(127), int64(7), int64(-8))
	f.Add(uint8(3), uint16(64), int64(5), int64(6))
	f.Add(uint8(4), uint16(64), int64(5), int64(6))
	f.Add(uint8(6), uint16(64), int64(5), int64(6))
	f.Add(uint8(7), uint16(64), int64(5), int64(6))
	f.Fuzz(func(t *testing.T, opSel uint8, sizeSel uint16, seedA, seedB int64) {
		backend := NewSIMDCPUBackend()
		if backend == nil {
			t.Skip("SIMD experiment disabled or CPU feature unavailable")
		}
		ops := []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog, OpSum, OpMean}
		dtypes := []dtype.DType{dtype.Float32, dtype.Float64}
		op := ops[int(opSel)%len(ops)]
		dt := dtypes[int(opSel/uint8(len(ops)))%len(dtypes)]
		n := int(sizeSel%225) + 32 // 32..256
		aVals := make([]float64, n)
		bVals := make([]float64, n)
		for i := 0; i < n; i++ {
			aVals[i] = float64(seedA%97)/7.0 + float64(i%11)*0.01
			bVals[i] = float64(seedB%89)/5.0 - float64(i%13)*0.02
			if op == OpDiv && bVals[i] == 0 {
				bVals[i] = 1
			}
			if i%17 == 0 {
				aVals[i] = math.Copysign(0, -1)
			}
			if i%19 == 0 && op != OpDiv {
				bVals[i] = 0
			}
		}
		a := typedFloatArg(t, dt, aVals)
		var gotOut, wantOut Argument
		if op == OpSum || op == OpMean {
			gotOut = typedFloatScalarOutput(t, dt)
			wantOut = typedFloatScalarOutput(t, dt)
		} else {
			gotOut = typedFloatOutput(t, dt, n)
			wantOut = typedFloatOutput(t, dt, n)
		}
		spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
		var call, refCall Invocation
		if op == OpNeg || op == OpReLU || op == OpExp || op == OpLog || op == OpSum || op == OpMean {
			call = Invocation{Inputs: []Argument{a}, Outputs: []Argument{gotOut}}
			refCall = Invocation{Inputs: []Argument{a}, Outputs: []Argument{wantOut}}
		} else {
			b := typedFloatArg(t, dt, bVals)
			call = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{gotOut}}
			refCall = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{wantOut}}
		}
		if err := Run(context.Background(), backend, spec, call); err != nil {
			t.Fatalf("simd: %v", err)
		}
		if err := Run(context.Background(), NewReferenceCPUBackend(), spec, refCall); err != nil {
			t.Fatalf("ref: %v", err)
		}
		tol, ok := DefaultTolerance(op, dt)
		if !ok {
			t.Fatalf("missing tolerance")
		}
		checkN := n
		if op == OpSum || op == OpMean {
			checkN = 1
		}
		for i := 0; i < checkN; i++ {
			got, err := readFloat(gotOut, int64(i), dt)
			if err != nil {
				t.Fatal(err)
			}
			want, err := readFloat(wantOut, int64(i), dt)
			if err != nil {
				t.Fatal(err)
			}
			if !tol.Close(got, want) {
				t.Fatalf("op=%s dt=%s n=%d i=%d got=%g want=%g", op, dt, n, i, got, want)
			}
		}
	})
}

func TestSIMDMatMulDifferentialAgainstReference(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, sz := range [][3]int64{{8, 8, 8}, {16, 8, 32}, {33, 17, 9}} {
			m, k, n := sz[0], sz[1], sz[2]
			aVals := make([]float64, m*k)
			bVals := make([]float64, k*n)
			for i := range aVals {
				aVals[i] = float64((i%13)-6) * 0.1
			}
			for i := range bVals {
				bVals[i] = float64((i%11)-5) * 0.2
			}
			a := typedFloatArg2DVals(t, dt, m, k, aVals)
			bb := typedFloatArg2DVals(t, dt, k, n, bVals)
			got := typedFloatOutput2D(t, dt, m, n)
			want := typedFloatOutput2D(t, dt, m, n)
			spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
			callGot := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{got}}
			callWant := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{want}}
			if err := Run(context.Background(), backend, spec, callGot); err != nil {
				t.Fatalf("simd: %v", err)
			}
			if err := Run(context.Background(), ref, spec, callWant); err != nil {
				t.Fatalf("ref: %v", err)
			}
			tol, ok := DefaultTolerance(OpMatMul, dt)
			if !ok {
				t.Fatal("missing tolerance")
			}
			for i := int64(0); i < m*n; i++ {
				gv, err := readFloat(got, i, dt)
				if err != nil {
					t.Fatal(err)
				}
				wv, err := readFloat(want, i, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(gv, wv) {
					t.Fatalf("dt=%s size=%dx%dx%d i=%d got=%g want=%g", dt, m, k, n, i, gv, wv)
				}
			}
		}
	}
}

func typedFloatArg2DVals(t *testing.T, dt dtype.DType, rows, cols int64, vals []float64) Argument {
	t.Helper()
	sh, err := shape.New(rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing}
	for i, v := range vals {
		if err := writeFloat(arg, int64(i), dt, v); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

// Bug hunt CP-3 (compute): exp SIMD pada rentang underflow harus
// menghasilkan subnormal kecil yang benar, bukan bit -Inf dari
// konstruksi exponent (n+1023) negatif (f64) atau negatif/Inf (f32).
func TestSIMDExpUnderflowRange(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	cases := []struct {
		dt   dtype.DType
		vals []float64
	}{
		{dtype.Float64, []float64{-720, -740, -709.5, -745, -708, -700}},
		{dtype.Float32, []float64{-88, -87.5, -87, -86, 88, 87.5}},
	}
	for _, tc := range cases {
		vals := make([]float64, 32)
		for i := range vals {
			vals[i] = tc.vals[i%len(tc.vals)]
		}
		in := typedFloatArg(t, tc.dt, vals)
		out := typedFloatOutput(t, tc.dt, 32)
		spec := KernelSpec{Operation: OpExp, DType: tc.dt, Layout: tensor.LayoutContiguous}
		if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("exp %s underflow run: %v", tc.dt, err)
		}
		for i, x := range vals {
			got, err := readFloat(out, int64(i), tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			want := math.Exp(x)
			if tc.dt == dtype.Float32 {
				want = float64(float32(math.Exp(x)))
			}
			if math.IsInf(got, 0) || math.IsNaN(got) {
				t.Fatalf("exp %s(%v) = %v, want finite %v", tc.dt, x, got, want)
			}
			if want == 0 {
				if got != 0 {
					t.Fatalf("exp %s(%v) = %v, want 0", tc.dt, x, got)
				}
				continue
			}
			if rel := math.Abs(got-want) / math.Abs(want); rel > 0.01 {
				t.Fatalf("exp %s(%v) = %v, want %v (rel=%g)", tc.dt, x, got, want, rel)
			}
		}
	}
}
