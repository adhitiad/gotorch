package nncompile

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustLinear(t *testing.T, name string, in, out int64, dt dtype.DType, bias bool) *nn.Linear {
	t.Helper()
	layer, err := nn.NewLinear(name, nn.LinearConfig{In: in, Out: out, DType: dt, Bias: bias, RNG: nn.NewRNG(7)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = layer.Close() })
	return layer
}

func eagerLinear(t *testing.T, layer *nn.Linear, x []float64, shape []int64) []float64 {
	t.Helper()
	tape, _ := nn.NewTape()
	defer tape.Close()
	nctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From(x, shape...)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	xv, err := tape.NewVariable(xt, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := layer.Forward(nctx, xv)
	if err != nil {
		t.Fatal(err)
	}
	val, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer val.Close()
	return readFloats(t, val)
}

func readFloats(t *testing.T, tn *tensor.Tensor) []float64 {
	t.Helper()
	meta, err := tn.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](tn)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(items))
		for i, item := range items {
			out[i] = float64(item)
		}
		return out
	case dtype.Float64:
		items, err := tensor.Read[float64](tn)
		if err != nil {
			t.Fatal(err)
		}
		return items
	default:
		t.Fatalf("unexpected dtype %s", meta.DType())
		return nil
	}
}

func assertClose(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len got=%d want=%d (%v vs %v)", label, len(got), len(want), got, want)
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-9+1e-9*math.Abs(want[i]) {
			t.Fatalf("%s[%d]: got %v want %v", label, i, got[i], want[i])
		}
	}
}

// T29.1: Linear dengan bias menurunkan transpose+matmul+add dan mengeksekusi
// dengan paritas numerik terhadap eksekusi eager pada input yang sama.
func TestT291LinearWithBiasLowersAndParity(t *testing.T) {
	layer := mustLinear(t, "fc", 3, 2, dtype.Float64, true)
	b := NewBuilder("linear-bias")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	if y == nil {
		t.Fatalf("Linear returned nil (builder err via Build)")
	}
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
	outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		t.Fatal(err)
	}
	for _, tval := range outs {
		defer tval.Close()
	}
	var got []float64
	for _, tval := range outs {
		got = readFloats(t, tval)
	}
	want := eagerLinear(t, layer, []float64{1, 2, 3, 4, 5, 6}, []int64{2, 3})
	assertClose(t, "compiled linear vs eager", got, want)
}

// T29.1: Linear tanpa bias; snapshot konstanta membeku saat lowering
// (memutakhirkan parameter eager sesudahnya tidak mengubah graph).
func TestT291LinearNoBiasConstantSnapshot(t *testing.T) {
	layer := mustLinear(t, "fc", 2, 2, dtype.Float64, false)
	b := NewBuilder("linear-nobias")
	x := b.Input(dtype.Float64, []int64{1, 2})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 1}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	run := func() []float64 {
		outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
		if err != nil {
			t.Fatal(err)
		}
		var vals []float64
		for _, tval := range outs {
			vals = readFloats(t, tval)
			_ = tval.Close()
		}
		return vals
	}
	before := run()
	assertClose(t, "no-bias", before, eagerLinear(t, layer, []float64{1, 1}, []int64{1, 2}))

	// Mutasi parameter eager sesudah lowering tidak mengubah graph.
	if err := layer.Weight.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] = 0
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	after := run()
	assertClose(t, "snapshot frozen", after, before)
}

// T29.1: dtype tak terdukung dan shape dinamis ditolak pada waktu lowering.
func TestT291RejectsUnsupportedDTypeAndDynamicShape(t *testing.T) {
	b := NewBuilder("bad-dtype")
	if v := b.Input(dtype.Int32, []int64{1, 2}); v != nil {
		t.Fatal("Int32 input accepted")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Build err=%v want ErrUnsupportedDType", err)
	}

	b2 := NewBuilder("bad-shape")
	if v := b2.Input(dtype.Float64, []int64{-1, 2}); v != nil {
		t.Fatal("dynamic shape accepted")
	}
	if _, err := b2.Build(); err == nil {
		t.Fatal("dynamic shape Build succeeded")
	}
}

// T29.1: Linear menuntut input rank-2; input rank-3 ditolak di lowering.
func TestT291LinearRejectsNonRank2(t *testing.T) {
	layer := mustLinear(t, "fc", 3, 2, dtype.Float64, true)
	b := NewBuilder("bad-rank")
	x := b.Input(dtype.Float64, []int64{2, 3, 4})
	if v := b.Linear(layer, x); v != nil {
		t.Fatal("rank-3 linear input accepted")
	}
	if _, err := b.Build(); err == nil {
		t.Fatal("Build succeeded for rank-3 linear")
	}
}

// T29.1: Activation ReLU diturunkan; varian tanpa skema IR ditolak eksplisit.
func TestT291ActivationLoweringBoundary(t *testing.T) {
	relu, err := nn.NewReLU("relu")
	if err != nil {
		t.Fatal(err)
	}
	defer relu.Close()
	b := NewBuilder("relu")
	x := b.Input(dtype.Float64, []int64{2})
	y := b.Activation(relu, x)
	if y == nil {
		t.Fatal("ReLU lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{-1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		t.Fatal(err)
	}
	for _, tval := range outs {
		assertClose(t, "compiled relu", readFloats(t, tval), []float64{0, 2})
		_ = tval.Close()
	}

	// GELU exact (erf) tidak memiliki kernel IR: tetap ditolak eksplisit.
	// (Sigmoid/Tanh/SiLU/GELU-tanh kini diturunkan; lihat test T29.2.)
	gelu, err := nn.NewGELU("gelu")
	if err != nil {
		t.Fatal(err)
	}
	defer gelu.Close()
	b2 := NewBuilder("gelu-exact")
	x2 := b2.Input(dtype.Float64, []int64{2})
	if v := b2.Activation(gelu, x2); v != nil {
		t.Fatal("GELU exact lowering accepted without erf kernel")
	}
	if _, err := b2.Build(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GELU Build err=%v want ErrUnsupportedOperation", err)
	}
}

// T29.1: ParameterInput ditandai sebagai parameter dan SeedParameterInputs
// menyematkan tensor parameter saat ini; graph tetap mengeksekusi tanpa
// konstanta tertanam.
func TestT291SeedParameterInputs(t *testing.T) {
	tape, _ := nn.NewTape()
	_ = tape
	layer := mustLinear(t, "fc", 2, 2, dtype.Float64, false)
	b := NewBuilder("seeded")
	x := b.Input(dtype.Float64, []int64{1, 2})
	// Weight sebagai input parameter: matmul langsung x @ W^T melalui
	// transpose node atas placeholder parameter.
	wParam := b.ParameterInput(dtype.Float64, []int64{2, 2})
	wt := b.applyAttrs(compiler.OpTranspose, compiler.NodeAttrs{compiler.AttrPerm: []int{1, 0}}, wParam)
	y := b.MatMul(x, wt)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	if !graph.IsParameter(wParam.ID) {
		t.Fatal("weight input not marked as parameter")
	}
	kind, err := graph.ValueKind(wParam.ID)
	if err != nil || kind != compiler.ValueKindParameter {
		t.Fatalf("ValueKind=%v err=%v want parameter", kind, err)
	}
	seeded, err := SeedParameterInputs(graph, map[compiler.ValueID]*nn.Parameter{wParam.ID: layer.WeightParameter()})
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	inputs := map[compiler.ValueID]any{x.ID: xt}
	for id, v := range seeded {
		inputs[id] = v
	}
	outs, err := compiler.RunCPU(context.Background(), graph, inputs)
	if err != nil {
		t.Fatal(err)
	}
	var got []float64
	for _, tval := range outs {
		got = readFloats(t, tval)
		_ = tval.Close()
	}
	want := eagerLinear(t, layer, []float64{1, 2}, []int64{1, 2})
	assertClose(t, "seeded linear vs eager", got, want)
	_ = tape.Close()
}
