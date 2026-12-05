package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestFusedElementwiseChainExecutesOnCPU(t *testing.T) {
	g := NewGraph("fused-chain-exec")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	c, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	mul, err := g.AddNode(OpMul, add.Outputs[0], c)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	fused, err := FuseGraph(g)
	if err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	if fused != 1 || countNodesByOp(g, OpType(FusedElementwiseChain)) != 1 {
		t.Fatalf("expected one fused_elementwise_chain node, fused=%d", fused)
	}

	am, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer am.Close()
	bm, err := tensor.From[float32]([]float32{10, 20, 30, 40}, 2, 2)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer bm.Close()
	cm, err := tensor.From[float32]([]float32{2, 2, 2, 2}, 2, 2)
	if err != nil {
		t.Fatalf("tensor c: %v", err)
	}
	defer cm.Close()
	inputs := map[ValueID]any{a.ID: am, b.ID: bm, c.ID: cm}

	compiled, err := RunCPU(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunCPU fused chain: %v", err)
	}
	eager, err := RunEager(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunEager fused chain: %v", err)
	}
	want, err := tensor.From[float32]([]float32{22, 44, 66, 88}, 2, 2)
	if err != nil {
		t.Fatalf("tensor want: %v", err)
	}
	defer want.Close()
	assertTensorClose(t, firstOutputTensor(t, compiled), want, 1e-5)
	assertTensorClose(t, firstOutputTensor(t, eager), want, 1e-5)
}
