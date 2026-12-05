package compute

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

var halfDtypes = []dtype.DType{dtype.Float16, dtype.BFloat16}

func encodeHalf(dt dtype.DType, v float64) uint16 {
	switch dt {
	case dtype.Float16:
		return uint16(tensor.Float32ToFloat16Bits(float32(v)))
	case dtype.BFloat16:
		return uint16(tensor.Float32ToBFloat16Bits(float32(v)))
	default:
		panic("encodeHalf: not a 16-bit float dtype")
	}
}

func decodeHalf(dt dtype.DType, bits uint16) float64 {
	switch dt {
	case dtype.Float16:
		return float64(tensor.Float16BitsToFloat32(tensor.Float16Bits(bits)))
	case dtype.BFloat16:
		return float64(tensor.BFloat16BitsToFloat32(tensor.BFloat16Bits(bits)))
	default:
		panic("decodeHalf: not a 16-bit float dtype")
	}
}

// roundHalf merepresentasikan kontrak compute: hitung di float64, lalu
// bulatkan sekali ke dtype storage.
func roundHalf(dt dtype.DType, v float64) float64 {
	return decodeHalf(dt, encodeHalf(dt, v))
}

func halfArgument(t *testing.T, dt dtype.DType, values []float64, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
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
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	raw := make([]byte, len(values)*2)
	for i, v := range values {
		binary.LittleEndian.PutUint16(raw[i*2:], encodeHalf(dt, v))
	}
	if len(raw) > 0 {
		if n, e := s.WriteAt(raw, 0); e != nil || n != len(raw) {
			t.Fatalf("write fixture: %d %v", n, e)
		}
	}
	return Argument{Metadata: meta, Storage: s}
}

func halfOutput(t *testing.T, dt dtype.DType, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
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
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	return Argument{Metadata: meta, Storage: s}
}

func readHalfFixture(t *testing.T, arg Argument, dt dtype.DType, n int) []float64 {
	t.Helper()
	raw := make([]byte, n*2)
	if n > 0 {
		got, err := arg.Storage.ReadAt(raw, 0)
		if err != nil || got != len(raw) {
			t.Fatalf("read fixture: %d %v", got, err)
		}
	}
	out := make([]float64, n)
	for i := range out {
		out[i] = decodeHalf(dt, binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return out
}

func runHalf(t *testing.T, dt dtype.DType, op string, inputs []Argument, out Argument, axes ...int) {
	t.Helper()
	backend := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous, Axes: axes}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: inputs, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("%s %s: %v", dt, op, err)
	}
}

func TestReferenceHalfElementwiseContract(t *testing.T) {
	type binaryCase struct {
		name string
		op   string
		a, b []float64
		fn   func(x, y float64) float64
	}
	av := []float64{1, -3, 7}
	bv := []float64{3, 2, 8}
	cases := []binaryCase{
		{"add", OpAdd, av, bv, func(x, y float64) float64 { return x + y }},
		{"sub", OpSub, av, bv, func(x, y float64) float64 { return x - y }},
		{"mul", OpMul, av, bv, func(x, y float64) float64 { return x * y }},
		{"div", OpDiv, av, bv, func(x, y float64) float64 { return x / y }},
		{"max", OpMax, av, bv, math.Max},
		{"min", OpMin, av, bv, math.Min},
	}
	for _, dt := range halfDtypes {
		for _, tc := range cases {
			t.Run(dt.String()+"/"+tc.name, func(t *testing.T) {
				a := halfArgument(t, dt, tc.a, 3)
				b := halfArgument(t, dt, tc.b, 3)
				out := halfOutput(t, dt, 3)
				runHalf(t, dt, tc.op, []Argument{a, b}, out)
				got := readHalfFixture(t, out, dt, 3)
				for i := range got {
					x := decodeHalf(dt, encodeHalf(dt, tc.a[i]))
					y := decodeHalf(dt, encodeHalf(dt, tc.b[i]))
					want := roundHalf(dt, tc.fn(x, y))
					if got[i] != want {
						t.Fatalf("idx=%d got=%g want=%g", i, got[i], want)
					}
				}
			})
		}
	}
}

func TestReferenceHalfRoundingAndOverflow(t *testing.T) {
	cases := []struct {
		dt   dtype.DType
		a, b float64
		want float64
	}{
		{dtype.Float16, 2048, 1, 2048},
		{dtype.Float16, 65504, 100, math.Inf(1)},
		{dtype.BFloat16, 1, 1.0 / 256, 1},
		{dtype.BFloat16, 1, 3.0 / 256, 1.015625},
	}
	for _, tc := range cases {
		t.Run(tc.dt.String(), func(t *testing.T) {
			a := halfArgument(t, tc.dt, []float64{tc.a}, 1)
			b := halfArgument(t, tc.dt, []float64{tc.b}, 1)
			out := halfOutput(t, tc.dt, 1)
			runHalf(t, tc.dt, OpAdd, []Argument{a, b}, out)
			got := readHalfFixture(t, out, tc.dt, 1)[0]
			if got != tc.want {
				t.Fatalf("%g + %g = %g, want %g", tc.a, tc.b, got, tc.want)
			}
		})
	}
}

func TestReferenceHalfSpecialValues(t *testing.T) {
	for _, dt := range halfDtypes {
		t.Run(dt.String(), func(t *testing.T) {
			nan := roundHalf(dt, math.NaN())
			cases := []struct {
				name  string
				a, b  float64
				op    string
				check func(float64) bool
			}{
				{"nan propagates", nan, 1, OpAdd, math.IsNaN},
				{"inf stays inf", math.Inf(1), 1, OpAdd, func(v float64) bool { return math.IsInf(v, 1) }},
				{"inf minus inf", math.Inf(1), math.Inf(-1), OpAdd, math.IsNaN},
				{"negative zero", math.Copysign(0, -1), math.Copysign(0, -1), OpAdd, func(v float64) bool {
					return v == 0 && math.Signbit(v)
				}},
			}
			for _, tc := range cases {
				a := halfArgument(t, dt, []float64{tc.a}, 1)
				b := halfArgument(t, dt, []float64{tc.b}, 1)
				out := halfOutput(t, dt, 1)
				runHalf(t, dt, tc.op, []Argument{a, b}, out)
				got := readHalfFixture(t, out, dt, 1)[0]
				if !tc.check(got) {
					t.Fatalf("%s: got %g", tc.name, got)
				}
			}
		})
	}
}

func TestReferenceHalfReductionAndMatMul(t *testing.T) {
	for _, dt := range halfDtypes {
		t.Run(dt.String()+"/sum", func(t *testing.T) {
			values := []float64{0.1, 0.2, 0.3}
			in := halfArgument(t, dt, values, 3)
			out := halfOutput(t, dt)
			runHalf(t, dt, OpSum, []Argument{in}, out)
			var total float64
			for _, v := range values {
				total += decodeHalf(dt, encodeHalf(dt, v))
			}
			want := roundHalf(dt, total)
			got := readHalfFixture(t, out, dt, 1)[0]
			if got != want {
				t.Fatalf("sum = %g, want %g", got, want)
			}
		})
		t.Run(dt.String()+"/matmul", func(t *testing.T) {
			av := []float64{1, 0.1, 0.2, -3}
			bv := []float64{2, 3, 4, 5}
			a := halfArgument(t, dt, av, 2, 2)
			b := halfArgument(t, dt, bv, 2, 2)
			out := halfOutput(t, dt, 2, 2)
			runHalf(t, dt, OpMatMul, []Argument{a, b}, out)
			got := readHalfFixture(t, out, dt, 4)
			for i := 0; i < 2; i++ {
				for j := 0; j < 2; j++ {
					var sum float64
					for k := 0; k < 2; k++ {
						x := decodeHalf(dt, encodeHalf(dt, av[i*2+k]))
						y := decodeHalf(dt, encodeHalf(dt, bv[k*2+j]))
						sum += x * y
					}
					want := roundHalf(dt, sum)
					if got[i*2+j] != want {
						t.Fatalf("[%d,%d] = %g, want %g", i, j, got[i*2+j], want)
					}
				}
			}
		})
	}
}

func TestReferenceHalfShapeOps(t *testing.T) {
	dt := dtype.Float16
	left := halfArgument(t, dt, []float64{1, 2}, 2)
	right := halfArgument(t, dt, []float64{3}, 1)
	concatOut := halfOutput(t, dt, 3)
	runHalf(t, dt, OpConcat, []Argument{left, right}, concatOut, 0)
	// concat memakai Axes[0]=0.
	got := readHalfFixture(t, concatOut, dt, 3)
	for i, want := range []float64{1, 2, 3} {
		if got[i] != want {
			t.Fatalf("concat[%d] = %g, want %g", i, got[i], want)
		}
	}

	cond := halfArgument(t, dt, []float64{1, 0}, 2)
	x := halfArgument(t, dt, []float64{1, 2}, 2)
	y := halfArgument(t, dt, []float64{3, 4}, 2)
	whereOut := halfOutput(t, dt, 2)
	runHalf(t, dt, OpWhere, []Argument{cond, x, y}, whereOut)
	got = readHalfFixture(t, whereOut, dt, 2)
	for i, want := range []float64{1, 4} {
		if got[i] != want {
			t.Fatalf("where[%d] = %g, want %g", i, got[i], want)
		}
	}
}

func TestReferenceHalfCoverageAndTolerance(t *testing.T) {
	matrix := DefaultCPUCoverage()
	for _, dt := range halfDtypes {
		entry, ok := matrix.Lookup(OpAdd, dt, tensor.LayoutContiguous, BackendReference)
		if !ok || entry.Status != CoverageCPUReference {
			t.Fatalf("%s add coverage = %+v ok=%v, want reference", dt, entry, ok)
		}
		if _, ok := matrix.Lookup(OpAdd, dt, tensor.LayoutContiguous, BackendSIMD); ok {
			t.Fatalf("%s add SIMD coverage must not be declared", dt)
		}
		tol, ok := DefaultTolerance(OpMatMul, dt)
		if !ok || !tol.Valid() || tol.Abs <= 0 || tol.Rel <= 0 {
			t.Fatalf("%s matmul tolerance = %+v ok=%v", dt, tol, ok)
		}
	}
	backend := NewReferenceCPUBackend()
	a := halfArgument(t, dtype.Float16, []float64{1}, 1)
	out := halfOutput(t, dtype.Float16, 1)
	if !backend.Supports(KernelSpec{Operation: OpAdd, DType: dtype.Float16, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, a}, Outputs: []Argument{out}}) {
		t.Fatal("reference backend must support float16 add")
	}
}
