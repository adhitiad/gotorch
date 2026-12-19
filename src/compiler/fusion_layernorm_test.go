package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// normMatMulFixture adalah graph layer_norm(x, gamma, beta) lalu matmul(w)
// dengan gamma/beta/w sebagai konstanta graph.
type normMatMulFixture struct {
	graph *Graph
	x     *Value
	ln    *Node
	mm    *Node
}

func mustTensorFrom(t *testing.T, dt dtype.DType, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	var (
		tv  *tensor.Tensor
		err error
	)
	if dt == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, value := range values {
			converted[i] = float32(value)
		}
		tv, err = tensor.From[float32](converted, dims...)
	} else {
		tv, err = tensor.From[float64](append([]float64(nil), values...), dims...)
	}
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	t.Cleanup(func() { _ = tv.Close() })
	return tv
}

func newNormMatMulFixture(t *testing.T, dt dtype.DType, rows, features, cols int64, epsilon float64) *normMatMulFixture {
	t.Helper()
	g := NewGraph("norm-matmul")
	x, err := g.AddValue(dt, []int64{rows, features})
	if err != nil {
		t.Fatalf("AddValue x: %v", err)
	}
	gamma, _ := g.AddValue(dt, []int64{features})
	beta, _ := g.AddValue(dt, []int64{features})
	weight, _ := g.AddValue(dt, []int64{features, cols})
	ln, err := g.AddNodeWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: epsilon}, x, gamma, beta)
	if err != nil {
		t.Fatalf("AddNode layer_norm: %v", err)
	}
	mm, err := g.AddNode(OpMatMul, ln.Outputs[0], weight)
	if err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	gammaValues := make([]float64, features)
	betaValues := make([]float64, features)
	for i := int64(0); i < features; i++ {
		gammaValues[i] = 0.2*float64(i) + 0.5
		betaValues[i] = -0.1 * float64(i)
	}
	weightValues := make([]float64, features*cols)
	for i := range weightValues {
		weightValues[i] = 0.05*float64(i) - 0.3
	}
	for id, values := range map[ValueID][]float64{gamma.ID: gammaValues, beta.ID: betaValues, weight.ID: weightValues} {
		if err := g.SetConstantValue(id, values); err != nil {
			t.Fatalf("SetConstantValue %d: %v", id, err)
		}
	}
	return &normMatMulFixture{graph: g, x: x, ln: ln, mm: mm}
}

func normInputTensor(t *testing.T, dt dtype.DType, rows, features int64) *tensor.Tensor {
	t.Helper()
	values := make([]float64, rows*features)
	for i := range values {
		values[i] = 0.3*float64(i) - 1
	}
	return mustTensorFrom(t, dt, values, rows, features)
}

func tensorFloats(t *testing.T, tv *tensor.Tensor) []float64 {
	t.Helper()
	if tv == nil {
		t.Fatal("nil tensor")
	}
	meta, err := tv.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	switch meta.DType() {
	case dtype.Float64:
		values, err := tensor.Read[float64](tv)
		if err != nil {
			t.Fatalf("Read float64: %v", err)
		}
		return values
	case dtype.Float32:
		values, err := tensor.Read[float32](tv)
		if err != nil {
			t.Fatalf("Read float32: %v", err)
		}
		out := make([]float64, len(values))
		for i, value := range values {
			out[i] = float64(value)
		}
		return out
	default:
		t.Fatalf("unsupported tensor dtype %s", meta.DType())
		return nil
	}
}

func runGraphOutput(t *testing.T, g *Graph, xID ValueID, x *tensor.Tensor, eager bool) []float64 {
	t.Helper()
	inputs := map[ValueID]any{xID: x}
	var (
		outputs map[ValueID]*tensor.Tensor
		err     error
	)
	if eager {
		outputs, err = RunEager(context.Background(), g, inputs)
	} else {
		outputs, err = RunCPU(context.Background(), g, inputs)
	}
	if err != nil {
		t.Fatalf("run graph (eager=%v): %v", eager, err)
	}
	defer func() {
		for _, tv := range outputs {
			_ = tv.Close()
		}
	}()
	for _, n := range g.Nodes() {
		if n.Op == OpOutput {
			return tensorFloats(t, outputs[n.Outputs[0].ID])
		}
	}
	t.Fatal("graph has no output node")
	return nil
}

func assertFloatsClose(t *testing.T, label string, got, want []float64, tolerance compute.Tolerance) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d != %d", label, len(got), len(want))
	}
	for i := range want {
		if !tolerance.Close(got[i], want[i]) {
			t.Fatalf("%s: index %d got %g want %g", label, i, got[i], want[i])
		}
	}
}

// TestLayerNormMatMulFusionPreservesOutputAndEpsilon memastikan fusion
// mempertahankan output (eager dan compiled) serta menyalin attr epsilon.
func TestLayerNormMatMulFusionPreservesOutputAndEpsilon(t *testing.T) {
	cases := []struct {
		name                 string
		dt                   dtype.DType
		rows, features, cols int64
		epsilon              float64
	}{
		{"f64", dtype.Float64, 2, 3, 2, 1e-5},
		{"f64-epsilon", dtype.Float64, 4, 5, 3, 1e-3},
		{"f32", dtype.Float32, 3, 4, 2, 1e-5},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fixture := newNormMatMulFixture(t, tc.dt, tc.rows, tc.features, tc.cols, tc.epsilon)
			if err := AssignInferredOutputs(fixture.graph); err != nil {
				t.Fatalf("AssignInferredOutputs: %v", err)
			}
			x := normInputTensor(t, tc.dt, tc.rows, tc.features)
			unfusedEager := runGraphOutput(t, fixture.graph, fixture.x.ID, x, true)
			unfusedCPU := runGraphOutput(t, fixture.graph, fixture.x.ID, x, false)

			fusedCount, err := FuseGraph(fixture.graph)
			if err != nil {
				t.Fatalf("FuseGraph: %v", err)
			}
			if fusedCount != 1 {
				t.Fatalf("fused count = %d, want 1", fusedCount)
			}
			if countNodesByOp(fixture.graph, OpLayerNorm) != 0 || countNodesByOp(fixture.graph, OpMatMul) != 0 {
				t.Fatal("original layer_norm/matmul nodes should be replaced")
			}
			var fused *Node
			for _, n := range fixture.graph.Nodes() {
				if n.Op == OpType(FusedLayerNormMatMul) {
					fused = n
				}
			}
			if fused == nil {
				t.Fatal("fused_layer_norm_matmul node not found")
			}
			if len(fused.Inputs) != 4 {
				t.Fatalf("fused inputs = %d, want 4 (x, gamma, beta, weight)", len(fused.Inputs))
			}
			if got := fused.Attrs[AttrEpsilon]; got != tc.epsilon {
				t.Fatalf("fused epsilon = %v, want %v", got, tc.epsilon)
			}
			ops, ok := fused.Attrs["fused_ops"].([]OpType)
			if !ok || len(ops) != 2 || ops[0] != OpLayerNorm || ops[1] != OpMatMul {
				t.Fatalf("fused_ops = %v, want [layer_norm matmul]", fused.Attrs["fused_ops"])
			}

			fusedEager := runGraphOutput(t, fixture.graph, fixture.x.ID, x, true)
			fusedCPU := runGraphOutput(t, fixture.graph, fixture.x.ID, x, false)
			tolerance, ok := compute.DefaultTolerance(compute.OpFusedLayerNormMatMul, tc.dt)
			if !ok {
				t.Fatalf("no tolerance for fused_layer_norm_matmul/%s", tc.dt)
			}
			assertFloatsClose(t, "fused eager vs unfused eager", fusedEager, unfusedEager, tolerance)
			assertFloatsClose(t, "fused compiled vs unfused eager", fusedCPU, unfusedEager, tolerance)
			assertFloatsClose(t, "fused compiled vs unfused compiled", fusedCPU, unfusedCPU, tolerance)
		})
	}
}
