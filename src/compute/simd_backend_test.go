package compute

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func typedFloatArg(t *testing.T, dt dtype.DType, values []float64) Argument {
	t.Helper()
	sh, err := shape.New(int64(len(values)))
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
	for i, value := range values {
		if err := writeFloat(arg, int64(i), dt, value); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func typedFloatOutput(t *testing.T, dt dtype.DType, count int) Argument {
	t.Helper()
	sh, err := shape.New(int64(count))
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
	return Argument{Metadata: meta, Storage: backing}
}

func typedFloatScalarOutput(t *testing.T, dt dtype.DType) Argument {
	t.Helper()
	sh, err := shape.New()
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
	return Argument{Metadata: meta, Storage: backing}
}

func typedFloatArg2D(t *testing.T, dt dtype.DType, rows, cols int64) Argument {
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
	n, _ := meta.Numel()
	for i := int64(0); i < n; i++ {
		v := float64((i%17)+1) * 0.1
		if err := writeFloat(arg, i, dt, v); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func typedFloatOutput2D(t *testing.T, dt dtype.DType, rows, cols int64) Argument {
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
	return Argument{Metadata: meta, Storage: backing}
}

func TestSIMDBackendDifferentialAgainstReference(t *testing.T) {
	optimized := NewSIMDCPUBackend()
	if optimized == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	if optimized.Kind() != BackendSIMD {
		t.Fatalf("kind=%v, want SIMD", optimized.Kind())
	}

	rng := rand.New(rand.NewSource(0x503006))
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, operation := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog} {
			t.Run(dt.String()+"/"+operation, func(t *testing.T) {
				const count = 1031
				aValues, bValues := make([]float64, count), make([]float64, count)
				for i := range aValues {
					aValues[i] = (rng.Float64()*2 - 1) * math.Pow10(rng.Intn(12)-6)
					bValues[i] = (rng.Float64()*2 - 1) * math.Pow10(rng.Intn(12)-6)
					if operation == OpDiv && bValues[i] == 0 {
						bValues[i] = 1
					}
				}
				aValues[0], bValues[0] = math.Copysign(0, -1), 1
				aValues[1], bValues[1] = math.Inf(1), 2
				aValues[2], bValues[2] = math.Inf(-1), math.Inf(1)
				aValues[3], bValues[3] = math.NaN(), 1
				aValues[4], bValues[4] = math.SmallestNonzeroFloat64, 2
				a := typedFloatArg(t, dt, aValues)
				simdOut, refOut := typedFloatOutput(t, dt, count), typedFloatOutput(t, dt, count)
				spec := KernelSpec{Operation: operation, DType: dt, Layout: tensor.LayoutContiguous}
				var callSIMD, callRef Invocation
				if operation == OpNeg || operation == OpReLU || operation == OpExp || operation == OpLog {
					callSIMD = Invocation{Inputs: []Argument{a}, Outputs: []Argument{simdOut}}
					callRef = Invocation{Inputs: []Argument{a}, Outputs: []Argument{refOut}}
				} else {
					b := typedFloatArg(t, dt, bValues)
					callSIMD = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{simdOut}}
					callRef = Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{refOut}}
				}
				if err := Run(context.Background(), optimized, spec, callSIMD); err != nil {
					t.Fatal(err)
				}
				if err := Run(context.Background(), NewReferenceCPUBackend(), spec, callRef); err != nil {
					t.Fatal(err)
				}
				tolerance, ok := DefaultTolerance(operation, dt)
				if !ok {
					t.Fatal("missing differential tolerance")
				}
				for i := 0; i < count; i++ {
					got, err := readFloat(simdOut, int64(i), dt)
					if err != nil {
						t.Fatal(err)
					}
					want, err := readFloat(refOut, int64(i), dt)
					if err != nil {
						t.Fatal(err)
					}
					if !tolerance.Close(got, want) {
						t.Fatalf("index %d: SIMD=%g reference=%g tolerance=%+v", i, got, want, tolerance)
					}
				}
			})
		}
		for _, operation := range []string{OpSum, OpMean} {
			t.Run(dt.String()+"/"+operation, func(t *testing.T) {
				const count = 1031
				aValues := make([]float64, count)
				for i := range aValues {
					aValues[i] = (rng.Float64()*2 - 1) * math.Pow10(rng.Intn(6)-3)
				}
				a := typedFloatArg(t, dt, aValues)
				simdOut, refOut := typedFloatScalarOutput(t, dt), typedFloatScalarOutput(t, dt)
				spec := KernelSpec{Operation: operation, DType: dt, Layout: tensor.LayoutContiguous}
				callSIMD := Invocation{Inputs: []Argument{a}, Outputs: []Argument{simdOut}}
				callRef := Invocation{Inputs: []Argument{a}, Outputs: []Argument{refOut}}
				if err := Run(context.Background(), optimized, spec, callSIMD); err != nil {
					t.Fatal(err)
				}
				if err := Run(context.Background(), NewReferenceCPUBackend(), spec, callRef); err != nil {
					t.Fatal(err)
				}
				tolerance, ok := DefaultTolerance(operation, dt)
				if !ok {
					t.Fatal("missing differential tolerance")
				}
				got, err := readFloat(simdOut, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				want, err := readFloat(refOut, 0, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tolerance.Close(got, want) {
					t.Fatalf("SIMD=%g reference=%g tolerance=%+v", got, want, tolerance)
				}
			})
		}
	}
}

func TestDefaultCPURegistryAlwaysHasScalarFallback(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	names := registry.Backends()
	if len(names) == 0 || names[len(names)-1] != "purego-reference" {
		t.Fatalf("backend order=%v, scalar fallback must be last", names)
	}
}

func TestDefaultCPURegistryRoutesUnsupportedOperationsToReference(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	input := floatArg(t, []float64{1}, 1)
	output := outputArg(t, 1)
	call := Invocation{Inputs: []Argument{input}, Outputs: []Argument{output}}
	spec := KernelSpec{Operation: OpExp, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	selected, err := registry.Select(spec, call)
	if err != nil {
		t.Fatal(err)
	}
	if selected.Kind() != BackendReference {
		t.Fatalf("selected backend %q, want scalar reference for unsupported SIMD operation", selected.Name())
	}
}

func TestSIMDBackendSupportMatrix(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	// Matriks dukungan SIMD eksplisit: contiguous, float32/float64, add/sub/mul/div/neg/relu/sum/mean, count >= 32.
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv} {
			a := typedFloatArg(t, dt, make([]float64, 32))
			b := typedFloatArg(t, dt, make([]float64, 32))
			out := typedFloatOutput(t, dt, 32)
			spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				t.Fatalf("expected supported: op=%s dt=%s", op, dt)
			}
		}
		for _, op := range []string{OpNeg, OpReLU, OpExp, OpLog} {
			a := typedFloatArg(t, dt, make([]float64, 32))
			out := typedFloatOutput(t, dt, 32)
			spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				t.Fatalf("expected supported: op=%s dt=%s", op, dt)
			}
		}
		for _, op := range []string{OpSum, OpMean} {
			a := typedFloatArg(t, dt, make([]float64, 32))
			out := typedFloatScalarOutput(t, dt)
			spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				t.Fatalf("expected supported: op=%s dt=%s", op, dt)
			}
		}
	}
	// Tidak didukung: count < 32, op tidak didukung.
	aSmall := typedFloatArg(t, dtype.Float64, make([]float64, 31))
	bSmall := typedFloatArg(t, dtype.Float64, make([]float64, 31))
	outSmall := typedFloatOutput(t, dtype.Float64, 31)
	if backend.Supports(KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{aSmall, bSmall}, Outputs: []Argument{outSmall}}) {
		t.Fatal("small workload should not be SIMD-supported")
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		a := typedFloatArg2D(t, dt, 8, 8)
		b := typedFloatArg2D(t, dt, 8, 8)
		out := typedFloatOutput2D(t, dt, 8, 8)
		if !backend.Supports(KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}) {
			t.Fatalf("expected matmul supported: %s", dt)
		}
	}
	// Truly unsupported op
	unsupIn := typedFloatArg(t, dtype.Float64, make([]float64, 32))
	unsupOut := typedFloatOutput(t, dtype.Float64, 32)
	if backend.Supports(KernelSpec{Operation: "not-an-op", DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{unsupIn}, Outputs: []Argument{unsupOut}}) {
		t.Fatal("unsupported op should not be SIMD-supported")
	}
}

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
