package compiler

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestLayerNormMatMulFusionRejections memastikan fusion ditolak untuk rank di
// luar rank-2, fitur tidak cocok, dtype berbeda, fan-out ganda, dan epsilon
// tidak valid.
func TestLayerNormMatMulFusionRejections(t *testing.T) {
	t.Run("rank3", func(t *testing.T) {
		g := NewGraph("rank3")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3, 4})
		gamma, _ := g.AddValue(dtype.Float64, []int64{4})
		beta, _ := g.AddValue(dtype.Float64, []int64{4})
		w, _ := g.AddValue(dtype.Float64, []int64{4, 2})
		ln, _ := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta)
		mm, _ := g.AddNode(OpMatMul, ln.Outputs[0], w)
		if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
			t.Fatal(err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatalf("rank-3 layer_norm+matmul should be valid IR: %v", err)
		}
		report := CheckFusionLegality(g, ln, mm)
		if report.Legal {
			t.Fatal("rank-3 layer_norm+matmul must not fuse")
		}
		if reasons := strings.Join(report.FailedReasons(), ";"); !strings.Contains(reasons, "rank-2") {
			t.Fatalf("rank rejection reason = %q, want rank-2 mention", reasons)
		}
		if fused, err := FuseGraph(g); err != nil || fused != 0 {
			t.Fatalf("FuseGraph = (%d, %v), want (0, nil)", fused, err)
		}
	})

	t.Run("internal-not-first", func(t *testing.T) {
		g := NewGraph("internal-not-first")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		gamma, _ := g.AddValue(dtype.Float64, []int64{3})
		beta, _ := g.AddValue(dtype.Float64, []int64{3})
		w, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		ln, _ := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta)
		mm, _ := g.AddNode(OpMatMul, w, ln.Outputs[0])
		report := CheckFusionLegality(g, ln, mm)
		if report.Legal {
			t.Fatal("layer_norm output as second matmul input must not fuse")
		}
		if reasons := strings.Join(report.FailedReasons(), ";"); !strings.Contains(reasons, "first matmul input") {
			t.Fatalf("position rejection reason = %q, want first matmul input mention", reasons)
		}
	})

	t.Run("feature-mismatch", func(t *testing.T) {
		g := NewGraph("feature-mismatch")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		gamma, _ := g.AddValue(dtype.Float64, []int64{3})
		beta, _ := g.AddValue(dtype.Float64, []int64{3})
		w, _ := g.AddValue(dtype.Float64, []int64{5, 2})
		ln, _ := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta)
		mm, _ := g.AddNode(OpMatMul, ln.Outputs[0], w)
		report := CheckFusionLegality(g, ln, mm)
		if report.Legal {
			t.Fatal("feature-mismatched layer_norm+matmul must not fuse")
		}
		if reasons := strings.Join(report.FailedReasons(), ";"); !strings.Contains(reasons, "features") {
			t.Fatalf("feature rejection reason = %q, want features mention", reasons)
		}
	})

	t.Run("dtype-mismatch", func(t *testing.T) {
		g := NewGraph("dtype-mismatch")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		gamma, _ := g.AddValue(dtype.Float32, []int64{3})
		beta, _ := g.AddValue(dtype.Float32, []int64{3})
		w, _ := g.AddValue(dtype.Float64, []int64{3, 2})
		ln, _ := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta)
		mm, _ := g.AddNode(OpMatMul, ln.Outputs[0], w)
		report := CheckFusionLegality(g, ln, mm)
		if report.Legal {
			t.Fatal("dtype-mismatched layer_norm+matmul must not fuse")
		}
		if reasons := strings.Join(report.FailedReasons(), ";"); !strings.Contains(reasons, "dtype") {
			t.Fatalf("dtype rejection reason = %q, want dtype mention", reasons)
		}
	})

	t.Run("fan-out", func(t *testing.T) {
		g := NewGraph("fan-out")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		gamma, _ := g.AddValue(dtype.Float64, []int64{3})
		beta, _ := g.AddValue(dtype.Float64, []int64{3})
		w, _ := g.AddValue(dtype.Float64, []int64{3, 2})
		ln, _ := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta)
		mm, _ := g.AddNode(OpMatMul, ln.Outputs[0], w)
		if _, err := g.AddNode(OpRelu, ln.Outputs[0]); err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
			t.Fatal(err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatal(err)
		}
		report := CheckFusionLegality(g, ln, mm)
		if report.Legal {
			t.Fatal("fan-out layer_norm output must not fuse")
		}
		if reasons := strings.Join(report.FailedReasons(), ";"); !strings.Contains(reasons, "fan_out") {
			t.Fatalf("fan-out rejection reason = %q, want fan_out mention", reasons)
		}
	})

	for _, epsilon := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		t.Run("epsilon-invalid", func(t *testing.T) {
			fixture := newNormMatMulFixture(t, dtype.Float64, 2, 3, 2, epsilon)
			if err := fixture.graph.ValidateWithArity(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("ValidateWithArity epsilon=%v err=%v, want ErrInvalidArgument", epsilon, err)
			}
			if fused, err := FuseGraph(fixture.graph); err == nil || fused != 0 {
				t.Fatalf("FuseGraph epsilon=%v = (%d, %v), want (0, error)", epsilon, fused, err)
			}
		})
	}
}

// TestLayerNormMatMulFusionGraphContract memastikan IR layer_norm dan fused op
// memvalidasi parameter, rank, dan output sesuai kontrak schema.
func TestLayerNormMatMulFusionGraphContract(t *testing.T) {
	t.Run("valid-inference", func(t *testing.T) {
		fixture := newNormMatMulFixture(t, dtype.Float64, 2, 3, 2, 1e-5)
		if err := AssignInferredOutputs(fixture.graph); err != nil {
			t.Fatalf("AssignInferredOutputs: %v", err)
		}
		if got := fixture.ln.Outputs[0].Shape; len(got) != 2 || got[0] != 2 || got[1] != 3 {
			t.Fatalf("layer_norm output shape = %v, want [2 3]", got)
		}
		if got := fixture.mm.Outputs[0].Shape; len(got) != 2 || got[0] != 2 || got[1] != 2 {
			t.Fatalf("matmul output shape = %v, want [2 2]", got)
		}
	})

	t.Run("missing-epsilon", func(t *testing.T) {
		g := NewGraph("missing-epsilon")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
		gamma, _ := g.AddValue(dtype.Float64, []int64{3})
		beta, _ := g.AddValue(dtype.Float64, []int64{3})
		if _, err := g.AddNode(OpLayerNorm, x, gamma, beta); err != nil {
			t.Fatal(err)
		}
		if err := g.ValidateWithArity(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("missing epsilon err=%v, want ErrInvalidArgument", err)
		}
	})

	t.Run("invalid-params", func(t *testing.T) {
		cases := []struct {
			name        string
			gamma, beta []int64
		}{
			{"gamma-rank2", []int64{3, 1}, []int64{3}},
			{"beta-feature", []int64{3}, []int64{2}},
		}
		for _, tc := range cases {
			g := NewGraph(tc.name)
			x, _ := g.AddValue(dtype.Float64, []int64{2, 3})
			gamma, _ := g.AddValue(dtype.Float64, tc.gamma)
			beta, _ := g.AddValue(dtype.Float64, tc.beta)
			if _, err := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta); err != nil {
				t.Fatal(err)
			}
			if err := AssignInferredOutputs(g); err == nil {
				t.Fatalf("%s: invalid layer_norm params accepted", tc.name)
			}
		}
	})

	t.Run("fused-rank3-rejected", func(t *testing.T) {
		g := NewGraph("fused-rank3")
		x, _ := g.AddValue(dtype.Float64, []int64{2, 3, 4})
		gamma, _ := g.AddValue(dtype.Float64, []int64{4})
		beta, _ := g.AddValue(dtype.Float64, []int64{4})
		w, _ := g.AddValue(dtype.Float64, []int64{4, 2})
		if _, err := g.AddNodeWithAttrs(OpType(FusedLayerNormMatMul), NodeAttrs{AttrEpsilon: 1e-5}, x, gamma, beta, w); err != nil {
			t.Fatal(err)
		}
		if err := AssignInferredOutputs(g); err == nil {
			t.Fatal("rank-3 fused_layer_norm_matmul accepted; kernel contract is rank-2")
		}
	})
}
