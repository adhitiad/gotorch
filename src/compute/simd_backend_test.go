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
