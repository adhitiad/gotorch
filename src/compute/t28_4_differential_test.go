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

// t284StridedArg membangun Argument dengan strides tidak-contiguous yang
// memuat nilai logis yang sama dengan argumen contiguous pasangannya.
// writeFloat menghormati strides saat menulis nilai logis row-major.
func t284StridedArg(t *testing.T, dt dtype.DType, dims, strides []int64, logical []float64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dt, sh, strides)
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
	for i, v := range logical {
		if err := writeFloat(arg, int64(i), dt, v); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func t284ReadAll(t *testing.T, arg Argument, dt dtype.DType) []float64 {
	t.Helper()
	count, err := arg.Metadata.Numel()
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, count)
	for i := int64(0); i < count; i++ {
		v, err := readFloat(arg, i, dt)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = v
	}
	return out
}

// t284AssertBitsEqual menuntut kesamaan bit-per-bit (bukan toleransi):
// jalur teroptimasi T28.3 dirancang bit-identical terhadap jalur generik.
func t284AssertBitsEqual(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len got=%d want=%d (%v vs %v)", label, len(got), len(want), got, want)
	}
	for i := range want {
		if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
			t.Fatalf("%s[%d]: bits got %v want %v", label, i, got[i], want[i])
		}
	}
}

func t284Run(t *testing.T, spec KernelSpec, inputs []Argument, out Argument) {
	t.Helper()
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: inputs, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run %s: %v", spec.Operation, err)
	}
}

// T28.4: elementwise contiguous (jalur raw T28.3) bit-identical terhadap
// jalur generik strided untuk nilai logis yang sama.
func TestT284ElementwiseStagedVsGeneric(t *testing.T) {
	aVals := []float64{0.5, -1.25, 2, 3.5, -0.75, 4.25}
	bVals := []float64{1.5, 0.25, -2, 0.5, 3, -1}
	cases := []struct {
		name string
		op   string
		dt   dtype.DType
	}{
		{"add_f64", OpAdd, dtype.Float64},
		{"mul_f64", OpMul, dtype.Float64},
		{"div_f64", OpDiv, dtype.Float64},
		{"add_f32", OpAdd, dtype.Float32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec := KernelSpec{Operation: tc.op, DType: tc.dt, Layout: tensor.LayoutContiguous}
			outC := fusedTestOut(t, tc.dt, []int64{2, 3})
			t284Run(t, spec, []Argument{
				fusedTestArg(t, tc.dt, []int64{2, 3}, aVals),
				fusedTestArg(t, tc.dt, []int64{2, 3}, bVals),
			}, outC)
			outS := fusedTestOut(t, tc.dt, []int64{2, 3})
			t284Run(t, spec, []Argument{
				t284StridedArg(t, tc.dt, []int64{2, 3}, []int64{5, 1}, aVals),
				t284StridedArg(t, tc.dt, []int64{2, 3}, []int64{5, 1}, bVals),
			}, outS)
			t284AssertBitsEqual(t, tc.op+" staged vs generic", t284ReadAll(t, outC, tc.dt), t284ReadAll(t, outS, tc.dt))
		})
	}

	// Unary exp pada contiguous vs strided.
	t.Run("exp_f64", func(t *testing.T) {
		spec := KernelSpec{Operation: OpExp, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		outC := fusedTestOut(t, dtype.Float64, []int64{3})
		t284Run(t, spec, []Argument{fusedTestArg(t, dtype.Float64, []int64{3}, aVals[:3])}, outC)
		outS := fusedTestOut(t, dtype.Float64, []int64{3})
		t284Run(t, spec, []Argument{t284StridedArg(t, dtype.Float64, []int64{3}, []int64{2}, aVals[:3])}, outS)
		t284AssertBitsEqual(t, "exp staged vs generic", t284ReadAll(t, outC, dtype.Float64), t284ReadAll(t, outS, dtype.Float64))
	})

	// Broadcast: argumen pertama strided memaksa jalur generik; hasil harus
	// tetap bit-identical dengan keduanya contiguous. Layout spec mengikuti
	// argumen pertama seperti pemanggilan existing (Supports memeriksa spec).
	t.Run("broadcast_add", func(t *testing.T) {
		spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		broad := []float64{10, 20, 30} // [1,3]
		outC := fusedTestOut(t, dtype.Float64, []int64{2, 3})
		t284Run(t, spec, []Argument{
			fusedTestArg(t, dtype.Float64, []int64{2, 3}, aVals),
			fusedTestArg(t, dtype.Float64, []int64{1, 3}, broad),
		}, outC)
		outS := fusedTestOut(t, dtype.Float64, []int64{2, 3})
		t284Run(t, spec, []Argument{
			t284StridedArg(t, dtype.Float64, []int64{2, 3}, []int64{5, 1}, aVals),
			fusedTestArg(t, dtype.Float64, []int64{1, 3}, broad),
		}, outS)
		t284AssertBitsEqual(t, "broadcast add staged vs generic", t284ReadAll(t, outC, dtype.Float64), t284ReadAll(t, outS, dtype.Float64))
	})
}

// T28.4: reduksi contiguous terstage bit-identical terhadap loop generik
// per elemen (urutan akumulasi sekuensial yang sama).
func TestT284ReductionStagedVsGeneric(t *testing.T) {
	vals := []float64{0.5, 1.25, -2, 3.75, 0.125, -0.5, 2.25, 1, -1.5, 0.75, 4, -3, 0.25, 1.5, -0.25, 2.5, 0.75, -1.25, 3.25, 0.5, -2.5, 1.75, 0.125, 2}
	// dims [4,6], strides generik [8,1] (baris dipad).
	for _, tc := range []struct {
		name string
		op   string
		dt   dtype.DType
	}{
		{"sum_f64", OpSum, dtype.Float64},
		{"mean_f64", OpMean, dtype.Float64},
		{"sum_f32", OpSum, dtype.Float32},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spec := KernelSpec{Operation: tc.op, DType: tc.dt, Layout: tensor.LayoutContiguous}
			outC := fusedTestOut(t, tc.dt, nil)
			t284Run(t, spec, []Argument{fusedTestArg(t, tc.dt, []int64{4, 6}, vals)}, outC)
			outS := fusedTestOut(t, tc.dt, nil)
			t284Run(t, spec, []Argument{t284StridedArg(t, tc.dt, []int64{4, 6}, []int64{8, 1}, vals)}, outS)
			t284AssertBitsEqual(t, tc.op+" staged vs generic", t284ReadAll(t, outC, tc.dt), t284ReadAll(t, outS, tc.dt))
		})
	}
}

// T28.4: conv contiguous terstage bit-identical terhadap jalur generik
// per-tap, termasuk kasus padded; dan deterministik antar-run.
func TestT284ConvStagedVsGeneric(t *testing.T) {
	xVals := make([]float64, 2*4*4)
	for i := range xVals {
		xVals[i] = float64(i%7)*0.25 - 0.5
	}
	wVals := []float64{0.5, -1, 0.25, 2, -0.5, 1, 0.75, -0.25, 1.5, -0.75, 0.5, 1.25, -1, 0.5, 2, -0.5, 0.25, 1, -1.5, 0.75}
	// x [1,2,4,4], w [3,2,2,2] -> out [1,3,3,3] (stride1 pad0) / [1,3,4,4] (pad1).
	for _, tc := range []struct {
		name string
		out  []int64
		pad  int
	}{
		{"valid", []int64{1, 3, 3, 3}, 0},
		{"padded", []int64{1, 3, 5, 5}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spec := KernelSpec{
				Operation: OpConv2D, DType: dtype.Float64, Layout: tensor.LayoutContiguous,
				Stride: []int{1, 1}, Padding: []int{tc.pad, tc.pad},
			}
			outC := fusedTestOut(t, dtype.Float64, tc.out)
			t284Run(t, spec, []Argument{
				fusedTestArg(t, dtype.Float64, []int64{1, 2, 4, 4}, xVals),
				fusedTestArg(t, dtype.Float64, []int64{3, 2, 2, 2}, wVals),
			}, outC)
			// Strided x: strides [96,24,6,1] (baris H dipad ke 6).
			outS := fusedTestOut(t, dtype.Float64, tc.out)
			t284Run(t, spec, []Argument{
				t284StridedArg(t, dtype.Float64, []int64{1, 2, 4, 4}, []int64{48, 24, 6, 1}, xVals),
				fusedTestArg(t, dtype.Float64, []int64{3, 2, 2, 2}, wVals),
			}, outS)
			// Catatan: strides di atas untuk x memakai padding baris; nilai
			// logis yang ditulis writeFloat menghormati strides tersebut,
			// tetapi total byte span = 48*1+24+... dihitung dari RequiredBytes
			// metadata, yang mengindeks secara logis. Bandingkan bit-exact:
			gotC := t284ReadAll(t, outC, dtype.Float64)
			gotS := t284ReadAll(t, outS, dtype.Float64)
			t284AssertBitsEqual(t, "conv staged vs generic", gotC, gotS)

			// Determinisme: run terstage kedua menghasilkan bit yang sama.
			outC2 := fusedTestOut(t, dtype.Float64, tc.out)
			t284Run(t, spec, []Argument{
				fusedTestArg(t, dtype.Float64, []int64{1, 2, 4, 4}, xVals),
				fusedTestArg(t, dtype.Float64, []int64{3, 2, 2, 2}, wVals),
			}, outC2)
			t284AssertBitsEqual(t, "conv staged run1 vs run2", t284ReadAll(t, outC2, dtype.Float64), gotC)
		})
	}
}

// T28.4: MatMul contiguous terblok bit-identical terhadap jalur generik
// strided, termasuk dimensi baris kosong.
func TestT284MatMulContiguousVsStrided(t *testing.T) {
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	aVals := []float64{1, 2, 3, 4, 5, 6} // [2,3]
	bVals := []float64{1, 0, 0, 1, 1, 1} // [3,2]
	outC := fusedTestOut(t, dtype.Float64, []int64{2, 2})
	t284Run(t, spec, []Argument{
		fusedTestArg(t, dtype.Float64, []int64{2, 3}, aVals),
		fusedTestArg(t, dtype.Float64, []int64{3, 2}, bVals),
	}, outC)
	outS := fusedTestOut(t, dtype.Float64, []int64{2, 2})
	t284Run(t, spec, []Argument{
		t284StridedArg(t, dtype.Float64, []int64{2, 3}, []int64{5, 1}, aVals),
		fusedTestArg(t, dtype.Float64, []int64{3, 2}, bVals),
	}, outS)
	t284AssertBitsEqual(t, "matmul contiguous vs strided", t284ReadAll(t, outC, dtype.Float64), t284ReadAll(t, outS, dtype.Float64))

	// Dimensi kosong: [0,3] x [3,2] -> [0,2] pada kedua jalur.
	outE := fusedTestOut(t, dtype.Float64, []int64{0, 2})
	t284Run(t, spec, []Argument{
		fusedTestArg(t, dtype.Float64, []int64{0, 3}, nil),
		fusedTestArg(t, dtype.Float64, []int64{3, 2}, bVals),
	}, outE)
	if got := t284ReadAll(t, outE, dtype.Float64); len(got) != 0 {
		t.Fatalf("empty matmul out len=%d want 0", len(got))
	}
}
