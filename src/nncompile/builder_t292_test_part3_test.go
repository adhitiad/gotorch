package nncompile

import (
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Audit T29.2: graph hasil lowering yang komposisional tetap paritas
// sesudah pipeline optimasi default (shape propagation, constant fold,
// CSE, DCE, layout, fusion).
func TestT292OptimizedPipelineParity(t *testing.T) {
	layer, err := nn.NewGELUTanh("gelu-opt")
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	b := NewBuilder("gelu-opt")
	x := b.Input(dtype.Float64, []int64{5})
	y := b.Activation(layer, x)
	if y == nil {
		t.Fatal("gelu_tanh lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compiler.RunPipeline(graph, &compiler.PassConfig{}); err != nil {
		t.Fatal(err)
	}
	values := []float64{-2, -0.5, 0, 0.7, 3}
	xt, err := tensor.From(values, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	want := eagerModule(t, layer, values, []int64{5})
	assertClose(t, "optimized gelu_tanh vs eager", got, want)
}

// Audit T29.2: run berulang pada graph dan input yang sama menghasilkan
// nilai yang sama persis (bit-identical), bukan hanya dalam toleransi.
func TestT292RepeatedRunsBitIdentical(t *testing.T) {
	layer := mustLinear(t, "fc", 3, 2, dtype.Float64, true)
	b := NewBuilder("bitidentical")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	run := func() []float64 {
		return runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	}
	first := run()
	if again := run(); !reflect.DeepEqual(first, again) {
		t.Fatalf("repeated runs differ bitwise: %v vs %v", first, again)
	}
}
