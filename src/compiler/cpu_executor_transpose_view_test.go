package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// buildTransposeMatMulGraph builds input A[m,k] @ transpose(W[n,k])
// dengan node transpose eksplisit seperti lowering Linear lama
// (nncompile.Builder.Linear sebelum jalur view executor), sehingga
// rantai transpose→matmul teruji apa adanya.
func buildTransposeMatMulGraph(t *testing.T, m, k, n int64) (*Graph, ValueID, ValueID, ValueID) {
	t.Helper()
	g := NewGraph("cpu-transpose-matmul")
	a, err := g.AddValue(dtype.Float32, []int64{m, k})
	if err != nil {
		t.Fatal(err)
	}
	w, err := g.AddValue(dtype.Float32, []int64{n, k})
	if err != nil {
		t.Fatal(err)
	}
	wt, err := g.AddNodeWithAttrs(OpTranspose, NodeAttrs{AttrPerm: []int{1, 0}}, w)
	if err != nil {
		t.Fatal(err)
	}
	mm, err := g.AddNode(OpMatMul, a, wt.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	out, err := g.AddNode(OpOutput, mm.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	return g, a.ID, w.ID, out.Outputs[0].ID
}

func runTransposeMatMulGraph(t *testing.T, g *Graph, aID, wID, outID ValueID, a, w *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Close()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(aID, a)
	engine.SetInputValue(wID, w)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("Run: %v", err)
	}
	outAny, ok := engine.Outputs()[outID]
	if !ok {
		t.Fatalf("output %d not found", outID)
	}
	out, ok := outAny.(*tensor.Tensor)
	if !ok {
		t.Fatalf("output is %T, want *tensor.Tensor", outAny)
	}
	return out
}

// TestCPUExecutorTransposeViewMatMulT48 membuktikan rantai
// transpose→matmul pada executor menghasilkan nilai yang sama
// dengan referensi float64 (akumulasi menaik k, bit-identical untuk
// nilai-nilai uji ini) ketika transpose rank-2 dieksekusi sebagai
// view — konsumen matmul membaca B tertranspos tanpa salinan.
func TestCPUExecutorTransposeViewMatMulT48(t *testing.T) {
	// A [2,3], W [4,3]; output = A @ Wᵀ [2,4].
	aVals := []float32{1, -2, 3, 0.5, 2, -1}
	wVals := []float32{
		2, 0, -1,
		1, 1, 1,
		-3, 2, 0.5,
		0.25, -0.5, 4,
	}
	g, aID, wID, outID := buildTransposeMatMulGraph(t, 2, 3, 4)
	a, err := tensor.From(aVals, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	w, err := tensor.From(wVals, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()

	out := runTransposeMatMulGraph(t, g, aID, wID, outID, a, w)
	defer out.Close()
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < 2; r++ {
		for j := 0; j < 4; j++ {
			acc := float64(0)
			for kk := 0; kk < 3; kk++ {
				acc += float64(aVals[r*3+kk]) * float64(wVals[j*3+kk])
			}
			want := float32(acc)
			if got[r*4+j] != want {
				t.Fatalf("out[%d,%d] = %v, want %v persis", r, j, got[r*4+j], want)
			}
		}
	}
	// Input tidak boleh berubah oleh eksekusi view.
	gotW, err := tensor.Read[float32](w)
	if err != nil {
		t.Fatal(err)
	}
	for i := range wVals {
		if gotW[i] != wVals[i] {
			t.Fatalf("bobot berubah pada index %d: got %v, want %v", i, gotW[i], wVals[i])
		}
	}
}

// TestCPUExecutorTransposeOnlyOutputsViewT48 membuktikan transpose
// rank-2 yang merupakan output graph sendiri menghasilkan view
// strided (bukan salinan contiguous): layout output harus Strided,
// nilai logis benar, dan menutup output tidak merusak input
// (semantik retain view).
func TestCPUExecutorTransposeOnlyOutputsViewT48(t *testing.T) {
	g := NewGraph("cpu-transpose-only")
	in, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	tn, err := g.AddNodeWithAttrs(OpTranspose, NodeAttrs{AttrPerm: []int{1, 0}}, in)
	if err != nil {
		t.Fatal(err)
	}
	outN, err := g.AddNode(OpOutput, tn.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}

	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Close()
	engine := NewExecutionEngine(plan, exec)

	src, err := tensor.From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	engine.SetInputValue(in.ID, src)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	outAny, ok := engine.Outputs()[outN.Outputs[0].ID]
	if !ok {
		t.Fatalf("output %d not found", outN.Outputs[0].ID)
	}
	out, ok := outAny.(*tensor.Tensor)
	if !ok {
		t.Fatalf("output is %T, want *tensor.Tensor", outAny)
	}
	meta, err := out.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.Layout() != tensor.LayoutStrided {
		t.Fatalf("layout output transpose = %s, want strided (jalur view tanpa salinan)", meta.Layout())
	}
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 4, 2, 5, 3, 6}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
	gotSrc, err := tensor.Read[float32](src)
	if err != nil {
		t.Fatalf("input rusak sesudah output view ditutup: %v", err)
	}
	for i, v := range []float32{1, 2, 3, 4, 5, 6} {
		if gotSrc[i] != v {
			t.Fatalf("input berubah pada index %d sesudah view ditutup: got %v, want %v", i, gotSrc[i], v)
		}
	}
}
