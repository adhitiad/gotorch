package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestFusedSigmoidMulDifferential membuktikan pola (Sigmoid, Mul) ter-fusi
// menjadi fused_sigmoid_mul dan node fused tersebut dieksekusi benar: hasilnya
// harus sama dengan sigmoid(x)*y (referensi float64 dibulatkan sekali ke
// float32, persis seperti kernel). Juga menguji kasus SiLU (y==x).
func TestFusedSigmoidMulDifferential(t *testing.T) {
	for _, tc := range []struct {
		name string
		y    []float32
	}{
		{"gating", []float32{1, 2, 0.5, -1}},
		{"silu", []float32{0, 0, 0, 0}}, // diisi dengan xVals di bawah (SiLU: y==x)
	} {
		t.Run(tc.name, func(t *testing.T) {
			xVals := []float32{-2, -0.5, 0.5, 2}
			yVals := tc.y
			if tc.name == "silu" {
				yVals = xVals
			}
			g := NewGraph("fused-sigmoid-mul-" + tc.name)
			x, err := g.AddValue(dtype.Float32, []int64{4})
			if err != nil {
				t.Fatalf("AddValue x: %v", err)
			}
			y, err := g.AddValue(dtype.Float32, []int64{4})
			if err != nil {
				t.Fatalf("AddValue y: %v", err)
			}
			sig, err := g.AddNode(OpSigmoid, x)
			if err != nil {
				t.Fatalf("AddNode sigmoid: %v", err)
			}
			mul, err := g.AddNode(OpMul, sig.Outputs[0], y)
			if err != nil {
				t.Fatalf("AddNode mul: %v", err)
			}
			if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
				t.Fatalf("AddNode output: %v", err)
			}
			if err := AssignInferredOutputs(g); err != nil {
				t.Fatalf("AssignInferredOutputs: %v", err)
			}

			nFused, err := FuseGraph(g)
			if err != nil {
				t.Fatalf("FuseGraph: %v", err)
			}
			if nFused != 1 {
				t.Fatalf("fusions = %d, want 1", nFused)
			}
			if got := countNodesByOp(g, OpType(FusedSigmoidMul)); got != 1 {
				t.Fatalf("fused_sigmoid_mul nodes = %d, want 1", got)
			}

			tx, err := tensor.From[float32](xVals, 4)
			if err != nil {
				t.Fatalf("tensor.From x: %v", err)
			}
			defer tx.Close()
			ty, err := tensor.From[float32](yVals, 4)
			if err != nil {
				t.Fatalf("tensor.From y: %v", err)
			}
			defer ty.Close()

			outs, err := RunEager(context.Background(), g, map[ValueID]any{x.ID: tx, y.ID: ty})
			if err != nil {
				t.Fatalf("RunEager: %v", err)
			}
			var outT *tensor.Tensor
			for _, tv := range outs {
				outT = tv
			}
			if outT == nil {
				t.Fatal("no output tensor")
			}
			got, rerr := tensor.Read[float32](outT)
			if rerr != nil {
				t.Fatalf("read output: %v", rerr)
			}
			for i := range got {
				// Referensi: sigmoid*x dalam float64, dibulatkan sekali ke float32.
				sig := 1.0 / (1.0 + math.Exp(float64(-xVals[i])))
				want := float32(sig * float64(yVals[i]))
				if math.Abs(float64(got[i]-want)) > 1e-5 {
					t.Errorf("fused_sigmoid_mul[%d] = %v, want %v", i, got[i], want)
				}
			}
			outT.Close()
		})
	}
}

// TestFusedSigmoidMulUnfusedParity memastikan hasil graph TIDAK ter-fusi
// (Sigmoid lalu Mul primitif) identik dengan hasil ter-fusi, sehingga fusion
// tidak mengubah semantik numerik.
func TestFusedSigmoidMulUnfusedParity(t *testing.T) {
	xVals := []float32{-1.5, 0.25, 3, -0.75}
	yVals := []float32{2, -1, 0.5, 4}

	buildGraph := func(t *testing.T) *Graph {
		t.Helper()
		g := NewGraph("parity")
		x, err := g.AddValue(dtype.Float32, []int64{4})
		if err != nil {
			t.Fatalf("AddValue x: %v", err)
		}
		y, err := g.AddValue(dtype.Float32, []int64{4})
		if err != nil {
			t.Fatalf("AddValue y: %v", err)
		}
		sig, err := g.AddNode(OpSigmoid, x)
		if err != nil {
			t.Fatalf("AddNode sigmoid: %v", err)
		}
		mul, err := g.AddNode(OpMul, sig.Outputs[0], y)
		if err != nil {
			t.Fatalf("AddNode mul: %v", err)
		}
		if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
			t.Fatalf("AddNode output: %v", err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatalf("AssignInferredOutputs: %v", err)
		}
		return g
	}

	// Jalankan unfused vs fused dan bandingkan.
	unfused := buildGraph(t)
	fused := buildGraph(t)
	if _, err := FuseGraph(fused); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}

	execGraph := func(t *testing.T, g *Graph) []float32 {
		t.Helper()
		// Temukan value input (placeholder) ber-urutan.
		var xs, ys *Value
		for _, v := range g.Values() {
			if v.From == nil {
				if xs == nil {
					xs = v
				} else if ys == nil {
					ys = v
				}
			}
		}
		if xs == nil || ys == nil {
			t.Fatal("input values not found")
		}
		tx, _ := tensor.From[float32](xVals, 4)
		defer tx.Close()
		ty, _ := tensor.From[float32](yVals, 4)
		defer ty.Close()
		outs, err := RunEager(context.Background(), g, map[ValueID]any{xs.ID: tx, ys.ID: ty})
		if err != nil {
			t.Fatalf("RunEager: %v", err)
		}
		var outT *tensor.Tensor
		for _, tv := range outs {
			outT = tv
		}
		got, err := tensor.Read[float32](outT)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		outT.Close()
		return got
	}

	unfusedGot := execGraph(t, unfused)
	fusedGot := execGraph(t, fused)
	if len(unfusedGot) != len(fusedGot) {
		t.Fatalf("len mismatch: unfused %d fused %d", len(unfusedGot), len(fusedGot))
	}
	for i := range unfusedGot {
		if unfusedGot[i] != fusedGot[i] {
			t.Errorf("index %d: unfused %v != fused %v", i, unfusedGot[i], fusedGot[i])
		}
	}
}
