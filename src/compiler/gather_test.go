package compiler

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func buildGatherTestGraph(t *testing.T, indicesDType dtype.DType) (*Graph, *Value, *Value, ValueID) {
	t.Helper()
	g := NewGraph("gather-test")
	table, err := g.AddValue(dtype.Float32, []int64{4, 3})
	if err != nil {
		t.Fatal(err)
	}
	indices, err := g.AddValue(indicesDType, []int64{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	node, err := g.AddNode(OpGather, table, indices)
	if err != nil {
		t.Fatal(err)
	}
	outNode, err := g.AddNode(OpOutput, node.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	return g, table, indices, outNode.Outputs[0].ID
}

func TestGatherExecutionParityCPUAndEager(t *testing.T) {
	graph, tableValue, indicesValue, outputID := buildGatherTestGraph(t, dtype.Int64)
	if err := AssignInferredOutputs(graph); err != nil {
		t.Fatalf("infer gather graph: %v", err)
	}
	gatherOut, ok := graph.Value(graph.Nodes()[0].Outputs[0].ID)
	if !ok || !reflect.DeepEqual(gatherOut.Shape, []int64{2, 2, 3}) || gatherOut.DType != dtype.Float32 {
		t.Fatalf("gather output value = %+v, want float32 [2 2 3]", gatherOut)
	}

	table, err := tensor.From([]float32{0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32}, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer table.Close()
	indices, err := tensor.From([]int64{2, 0, 3, 2}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer indices.Close()
	inputs := map[ValueID]any{tableValue.ID: table, indicesValue.ID: indices}
	want := []float32{20, 21, 22, 0, 1, 2, 30, 31, 32, 20, 21, 22}

	cpuOuts, err := RunCPU(context.Background(), graph, inputs)
	if err != nil {
		t.Fatalf("RunCPU gather: %v", err)
	}
	cpuTensor := cpuOuts[outputID]
	cpuValues, err := tensor.Read[float32](cpuTensor)
	_ = cpuTensor.Close()
	if err != nil || !reflect.DeepEqual(cpuValues, want) {
		t.Fatalf("RunCPU gather values = %v, %v; want %v", cpuValues, err, want)
	}

	eagerOuts, err := RunEager(context.Background(), graph, inputs)
	if err != nil {
		t.Fatalf("RunEager gather: %v", err)
	}
	eagerTensor := eagerOuts[outputID]
	eagerValues, err := tensor.Read[float32](eagerTensor)
	_ = eagerTensor.Close()
	if err != nil || !reflect.DeepEqual(eagerValues, want) {
		t.Fatalf("RunEager gather values = %v, %v; want %v", eagerValues, err, want)
	}
}

func TestGatherRejectsOutOfRangeAndBadIndexDType(t *testing.T) {
	graph, tableValue, indicesValue, _ := buildGatherTestGraph(t, dtype.Int64)
	table, err := tensor.From([]float32{0, 1, 2, 10, 11, 12}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer table.Close()
	indices, err := tensor.From([]int64{0, 5}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer indices.Close()
	inputs := map[ValueID]any{tableValue.ID: table, indicesValue.ID: indices}
	if _, err := RunCPU(context.Background(), graph, inputs); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("RunCPU out-of-range error = %v, want ErrOutOfBounds", err)
	}
	if _, err := RunEager(context.Background(), graph, inputs); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("RunEager out-of-range error = %v, want ErrOutOfBounds", err)
	}

	badGraph, _, _, _ := buildGatherTestGraph(t, dtype.Float32)
	if _, err := LowerGraph(badGraph, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("float indices must fail gather lowering/inference")
	}
}
