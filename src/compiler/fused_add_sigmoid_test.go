package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestFusedAddSigmoidPattern membuktikan legalitas pola baru: pasangan
// Add->Sigmoid dapat difusi, sigmoid bukan fusion boundary, dan tipe
// fused terpetakan dari registry pola.
func TestFusedAddSigmoidPattern(t *testing.T) {
	if !CanFuse(OpAdd, OpSigmoid) {
		t.Fatal("CanFuse(Add, Sigmoid) = false, want true")
	}
	if got := fusedOpType(OpAdd, OpSigmoid); got != string(FusedAddSigmoid) {
		t.Fatalf("fusedOpType(Add,Sigmoid)=%q, want %q", got, FusedAddSigmoid)
	}
	if IsFusionBoundary(OpSigmoid) {
		t.Fatal("OpSigmoid must not be a fusion boundary once fused_add_sigmoid exists")
	}
	if kind := FusionKindOf(OpSigmoid); kind != FusionKindActivation {
		t.Fatalf("FusionKindOf(Sigmoid)=%v, want Activation", kind)
	}
	// Pasangan lain tetap tidak legal: pola hanya untuk Add->Sigmoid.
	if CanFuse(OpMul, OpSigmoid) {
		t.Fatal("CanFuse(Mul, Sigmoid) = true, want false (no such pattern)")
	}
	if CanFuse(OpSigmoid, OpAdd) {
		t.Fatal("CanFuse(Sigmoid, Add) = true, want false (direction matters)")
	}
}

// TestFusionBroadcastLegality membuktikan aturan shape elementwise
// menerima input broadcast-compatible (bias rank-1) dan menolak yang
// tidak kompatibel, selaras inferensi dan kernel fused.
func TestFusionBroadcastLegality(t *testing.T) {
	g := NewGraph("fusion-broadcast")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	bias, _ := g.AddValue(dtype.Float32, []int64{3})
	add, err := g.AddNode(OpAdd, a, bias)
	if err != nil {
		t.Fatal(err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	report := CheckFusionLegality(g, add, relu)
	if !report.Legal {
		t.Fatalf("broadcast add+relu reported illegal: %v", report.FailedReasons())
	}
	if report.PatternID != "fused_add_relu" {
		t.Fatalf("PatternID=%q, want fused_add_relu", report.PatternID)
	}

	g2 := NewGraph("fusion-incompatible")
	a2, _ := g2.AddValue(dtype.Float32, []int64{2, 3})
	b2, _ := g2.AddValue(dtype.Float32, []int64{4})
	add2, err := g2.AddNode(OpAdd, a2, b2)
	if err != nil {
		t.Fatal(err)
	}
	relu2, err := g2.AddNode(OpRelu, add2.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	report2 := CheckFusionLegality(g2, add2, relu2)
	if report2.Legal {
		t.Fatal("incompatible shapes reported legal for fusion")
	}
}

func fusedOpPresent(g *Graph, op OpType) bool {
	for _, n := range g.Nodes() {
		if n.Op == op {
			return true
		}
	}
	return false
}

// TestFusedAddSigmoidPipelineParity membuktikan pipeline default
// (termasuk fusion) membentuk node fused_add_sigmoid dan hasilnya
// bit-identical terhadap graph tak-termfusi pada float64 untuk RunCPU
// maupun RunEager.
func TestFusedAddSigmoidPipelineParity(t *testing.T) {
	aVals := []float64{-2, 0, 3}
	cVals := []float64{1, -0.5, -1}

	buildRun := func(t *testing.T, optimize bool, eager bool) []float64 {
		t.Helper()
		g := NewGraph("add-sigmoid")
		a, err := g.AddValue(dtype.Float64, []int64{3})
		if err != nil {
			t.Fatal(err)
		}
		c, err := g.AddValue(dtype.Float64, []int64{3})
		if err != nil {
			t.Fatal(err)
		}
		add, err := g.AddNode(OpAdd, a, c)
		if err != nil {
			t.Fatal(err)
		}
		sig, err := g.AddNode(OpSigmoid, add.Outputs[0])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, sig.Outputs[0]); err != nil {
			t.Fatal(err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatal(err)
		}
		if optimize {
			if _, err := RunPipeline(g, &PassConfig{}); err != nil {
				t.Fatal(err)
			}
			if !fusedOpPresent(g, OpType(FusedAddSigmoid)) {
				t.Fatal("pipeline did not form fused_add_sigmoid node")
			}
		}
		ta, err := tensor.From(aVals, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer ta.Close()
		tc, err := tensor.From(cVals, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer tc.Close()
		inputs := map[ValueID]any{a.ID: ta, c.ID: tc}
		var outs map[ValueID]*tensor.Tensor
		if eager {
			outs, err = RunEager(context.Background(), g, inputs)
		} else {
			outs, err = RunCPU(context.Background(), g, inputs)
		}
		if err != nil {
			t.Fatal(err)
		}
		out := firstOutputTensor(t, outs)
		defer out.Close()
		vals, err := tensor.Read[float64](out)
		if err != nil {
			t.Fatal(err)
		}
		return vals
	}

	plain := buildRun(t, false, false)
	fused := buildRun(t, true, false)
	fusedEager := buildRun(t, true, true)
	for i := range plain {
		want := 1 / (1 + math.Exp(-(aVals[i] + cVals[i])))
		if math.Float64bits(plain[i]) != math.Float64bits(want) {
			t.Fatalf("[%d] unfused bits got %v want %v", i, plain[i], want)
		}
		if math.Float64bits(fused[i]) != math.Float64bits(plain[i]) {
			t.Fatalf("[%d] fused bits got %v want %v", i, fused[i], plain[i])
		}
		if math.Float64bits(fusedEager[i]) != math.Float64bits(plain[i]) {
			t.Fatalf("[%d] fused eager bits got %v want %v", i, fusedEager[i], plain[i])
		}
	}
}
