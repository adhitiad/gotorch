package compiler

import (
	"context"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func buildConcatTestGraph(t *testing.T, aShape, bShape []int64, axis int, bDType dtype.DType) (*Graph, *Value, *Value, ValueID) {
	t.Helper()
	g := NewGraph("concat-test")
	a, err := g.AddValue(dtype.Float64, aShape)
	if err != nil {
		t.Fatal(err)
	}
	b, err := g.AddValue(bDType, bShape)
	if err != nil {
		t.Fatal(err)
	}
	node, err := g.AddNodeWithAttrs(OpConcat, NodeAttrs{AttrAxis: axis}, a, b)
	if err != nil {
		t.Fatal(err)
	}
	outNode, err := g.AddNode(OpOutput, node.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	return g, a, b, outNode.Outputs[0].ID
}

func TestConcatExecutionParityCPUAndEager(t *testing.T) {
	cases := []struct {
		name      string
		axis      int
		bShape    []int64
		wantShape []int64
		bValues   []float64
		want      []float64
	}{
		{
			name: "axis1", axis: 1, bShape: []int64{2, 2}, wantShape: []int64{2, 5},
			bValues: []float64{20, 21, 30, 31},
			want:    []float64{0, 1, 2, 20, 21, 10, 11, 12, 30, 31},
		},
		{
			name: "axis-1", axis: -1, bShape: []int64{2, 2}, wantShape: []int64{2, 5},
			bValues: []float64{20, 21, 30, 31},
			want:    []float64{0, 1, 2, 20, 21, 10, 11, 12, 30, 31},
		},
		{
			name: "axis0", axis: 0, bShape: []int64{1, 3}, wantShape: []int64{3, 3},
			bValues: []float64{20, 21, 22},
			want:    []float64{0, 1, 2, 10, 11, 12, 20, 21, 22},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			graph, aValue, bValue, outputID := buildConcatTestGraph(t, []int64{2, 3}, tc.bShape, tc.axis, dtype.Float64)
			if err := AssignInferredOutputs(graph); err != nil {
				t.Fatalf("infer concat graph: %v", err)
			}
			concatOut, ok := graph.Value(graph.Nodes()[0].Outputs[0].ID)
			if !ok || !reflect.DeepEqual(concatOut.Shape, tc.wantShape) || concatOut.DType != dtype.Float64 {
				t.Fatalf("concat output = %+v, want float64 %v", concatOut, tc.wantShape)
			}
			a, err := tensor.From([]float64{0, 1, 2, 10, 11, 12}, 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			b, err := tensor.From(tc.bValues, tc.bShape...)
			if err != nil {
				t.Fatal(err)
			}
			defer b.Close()
			inputs := map[ValueID]any{aValue.ID: a, bValue.ID: b}

			cpuOuts, err := RunCPU(context.Background(), graph, inputs)
			if err != nil {
				t.Fatalf("RunCPU concat: %v", err)
			}
			cpuTensor := cpuOuts[outputID]
			cpuValues, err := tensor.Read[float64](cpuTensor)
			_ = cpuTensor.Close()
			if err != nil || !reflect.DeepEqual(cpuValues, tc.want) {
				t.Fatalf("RunCPU concat values = %v, %v; want %v", cpuValues, err, tc.want)
			}

			eagerOuts, err := RunEager(context.Background(), graph, inputs)
			if err != nil {
				t.Fatalf("RunEager concat: %v", err)
			}
			eagerTensor := eagerOuts[outputID]
			eagerValues, err := tensor.Read[float64](eagerTensor)
			_ = eagerTensor.Close()
			if err != nil || !reflect.DeepEqual(eagerValues, tc.want) {
				t.Fatalf("RunEager concat values = %v, %v; want %v", eagerValues, err, tc.want)
			}
		})
	}
}

func TestConcatRejectsMismatchedShapesAndAxis(t *testing.T) {
	// Dimensi selain axis berbeda harus gagal pada inferensi.
	graph, _, _, _ := buildConcatTestGraph(t, []int64{2, 3}, []int64{3, 3}, 1, dtype.Float64)
	if _, err := LowerGraph(graph, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("concat with mismatched non-axis dimension must fail lowering")
	}
	// Axis di luar rentang harus gagal.
	graph, _, _, _ = buildConcatTestGraph(t, []int64{2, 3}, []int64{2, 2}, 5, dtype.Float64)
	if _, err := LowerGraph(graph, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("concat with out-of-range axis must fail lowering")
	}
	// Dtype input berbeda harus gagal.
	graph, _, _, _ = buildConcatTestGraph(t, []int64{2, 3}, []int64{2, 2}, 1, dtype.Float32)
	if _, err := LowerGraph(graph, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("concat with mismatched input dtypes must fail lowering")
	}
	// Attr axis hilang harus gagal.
	g := NewGraph("concat-no-axis")
	a, _ := g.AddValue(dtype.Float64, []int64{2, 3})
	b, _ := g.AddValue(dtype.Float64, []int64{2, 2})
	node, err := g.AddNode(OpConcat, a, b)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, node.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := LowerGraph(g, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("concat without axis attr must fail lowering")
	}
}
