package nncompile

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T29.2 lifecycle: eksekusi berulang konsisten, mutasi input antar-run
// teramati, dan mode konstanta membekukan snapshot parameter (update
// eager sesudahnya tidak mengubah graph terkompilasi).
func TestT292LifecycleRepeatedMutationAndSnapshot(t *testing.T) {
	layer := mustLinear(t, "fc", 2, 2, dtype.Float64, true)
	b := NewBuilder("lifecycle")
	x := b.Input(dtype.Float64, []int64{1, 2})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	run := func() []float64 {
		return runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	}

	first := run()
	assertClose(t, "run1 vs eager", first, eagerLinear(t, layer, []float64{1, 2}, []int64{1, 2}))
	assertClose(t, "repeated run identical", run(), first)

	if err := tensor.Write[float64](xt, []float64{3, -1}); err != nil {
		t.Fatal(err)
	}
	second := run()
	assertClose(t, "mutated input run vs eager", second, eagerLinear(t, layer, []float64{3, -1}, []int64{1, 2}))

	if err := layer.Weight.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] = 0
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	assertClose(t, "constant snapshot frozen after eager update", run(), second)
}

// T29.2 lifecycle: mode ParameterInput + SeedParameterInputs mengamati
// update parameter antar-run tanpa menurunkan ulang graph.
func TestT292SeededParameterUpdateObserved(t *testing.T) {
	layer := mustLinear(t, "fc", 2, 2, dtype.Float64, false)
	b := NewBuilder("seeded-update")
	x := b.Input(dtype.Float64, []int64{1, 2})
	wParam := b.ParameterInput(dtype.Float64, []int64{2, 2})
	wt := b.Transpose(wParam, []int{1, 0})
	y := b.MatMul(x, wt)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	run := func() []float64 {
		seeded, err := SeedParameterInputs(graph, map[compiler.ValueID]*nn.Parameter{wParam.ID: layer.WeightParameter()})
		if err != nil {
			t.Fatal(err)
		}
		inputs := map[compiler.ValueID]any{x.ID: xt}
		for id, v := range seeded {
			inputs[id] = v
		}
		return runCompiledGraph(t, graph, inputs)
	}

	before := run()
	assertClose(t, "seeded before update vs eager", before, eagerLinear(t, layer, []float64{1, 2}, []int64{1, 2}))

	if err := layer.Weight.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] = -values[i]
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	after := run()
	assertClose(t, "seeded after update vs eager", after, eagerLinear(t, layer, []float64{1, 2}, []int64{1, 2}))
	same := true
	for i := range before {
		if before[i] != after[i] {
			same = false
		}
	}
	if same {
		t.Fatal("seeded parameter update had no observable effect")
	}
}

// T29.2 lifecycle: cancellation sebelum eksekusi gagal eksplisit tanpa
// output parsial; executor yang sudah ditutup tidak memakai konstanta
// basi pada run berikutnya, sementara output run sebelumnya tetap
// terbaca oleh pemiliknya.
func TestT292CancellationAndExecutorClose(t *testing.T) {
	layer := mustLinear(t, "fc", 2, 2, dtype.Float64, true)
	b := NewBuilder("lifecycle-close")
	x := b.Input(dtype.Float64, []int64{1, 2})
	y := b.Linear(layer, x)
	outVal := b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	outs, err := compiler.RunCPU(ctx, graph, map[compiler.ValueID]any{x.ID: xt})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled RunCPU err=%v want context.Canceled", err)
	}
	if outs != nil {
		t.Fatal("cancelled RunCPU returned partial outputs")
	}

	plan, err := compiler.LowerGraph(graph, compiler.NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	exec, err := compiler.NewDefaultCPUExecutor(plan)
	if err != nil {
		t.Fatal(err)
	}
	if err := exec.LoadConstants(graph); err != nil {
		t.Fatal(err)
	}
	engine := compiler.NewExecutionEngine(plan, exec)
	engine.SetInputValue(x.ID, xt)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	raw, ok := engine.Outputs()[outVal.ID]
	if !ok {
		t.Fatalf("engine outputs missing %d", outVal.ID)
	}
	first, ok := raw.(*tensor.Tensor)
	if !ok {
		t.Fatalf("engine output type %T, want *tensor.Tensor", raw)
	}
	want := eagerLinear(t, layer, []float64{1, 2}, []int64{1, 2})
	assertClose(t, "manual executor run vs eager", readFloats(t, first), want)

	if err := exec.Close(); err != nil {
		t.Fatal(err)
	}
	// Output run pertama adalah milik pemanggil dan tetap terbaca
	// sesudah executor ditutup.
	assertClose(t, "first output readable after executor close", readFloats(t, first), want)
	_ = first.Close()

	if err := engine.Run(context.Background(), nil); err == nil {
		t.Fatal("run after executor close succeeded; stale constants must not be reused")
	}
}

// eagerChain menjalankan rantai layer eager berurutan untuk paritas
// lowering berantai.
func eagerChain(t *testing.T, layers []forwardModule, values []float64, shape []int64) []float64 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	nctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From(values, shape...)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	cur, err := tape.NewVariable(xt, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range layers {
		cur, err = m.Forward(nctx, cur)
		if err != nil {
			t.Fatal(err)
		}
	}
	val, err := cur.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer val.Close()
	return readFloats(t, val)
}

// Audit T29.2: lowering berantai harus bekerja — output node antara belum
// memiliki dtype/shape terinfer sampai Build, jadi builder wajib
// menginfer per node agar layer berikutnya dapat memeriksa metadata
// (dtype konstanta skalar GELU-tanh, rank/channel Conv2D/Linear).
func TestT292ChainedLoweringParity(t *testing.T) {
	// Conv2D -> GELU-tanh.
	conv := mustConv(t, "chain-conv", nn.Conv2DConfig{
		InChannels: 2, OutChannels: 3, KernelH: 3, KernelW: 3,
		Stride: 1, Padding: 1, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(21),
	})
	geluTanh, err := nn.NewGELUTanh("chain-gelu")
	if err != nil {
		t.Fatal(err)
	}
	defer geluTanh.Close()
	b := NewBuilder("conv-gelu")
	x := b.Input(dtype.Float64, []int64{1, 2, 4, 4})
	y := b.Activation(geluTanh, b.Conv2D(conv, x))
	if y == nil {
		t.Fatal("chained Conv2D->GELU-tanh lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	values := patternValues(32)
	xt, err := tensor.From(values, 1, 2, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	want := eagerChain(t, []forwardModule{conv, geluTanh}, values, []int64{1, 2, 4, 4})
	assertClose(t, "chained conv->gelu_tanh vs eager", got, want)

	// Conv2D -> Conv2D.
	conv2 := mustConv(t, "chain-conv2", nn.Conv2DConfig{
		InChannels: 3, OutChannels: 2, KernelH: 2, KernelW: 2,
		Stride: 1, Padding: 0, DType: dtype.Float64, Bias: false, RNG: nn.NewRNG(23),
	})
	b2 := NewBuilder("conv-conv")
	x2 := b2.Input(dtype.Float64, []int64{1, 2, 4, 4})
	y2 := b2.Conv2D(conv2, b2.Conv2D(conv, x2))
	if y2 == nil {
		t.Fatal("chained Conv2D->Conv2D lowering returned nil")
	}
	b2.Output(y2)
	graph2, err := b2.Build()
	if err != nil {
		t.Fatal(err)
	}
	got2 := runCompiledGraph(t, graph2, map[compiler.ValueID]any{x2.ID: xt})
	want2 := eagerChain(t, []forwardModule{conv, conv2}, values, []int64{1, 2, 4, 4})
	assertClose(t, "chained conv->conv vs eager", got2, want2)

	// Linear -> Linear.
	fc1 := mustLinear(t, "chain-fc1", 3, 4, dtype.Float64, true)
	fc2 := mustLinear(t, "chain-fc2", 4, 2, dtype.Float64, true)
	b3 := NewBuilder("lin-lin")
	x3 := b3.Input(dtype.Float64, []int64{2, 3})
	y3 := b3.Linear(fc2, b3.Linear(fc1, x3))
	if y3 == nil {
		t.Fatal("chained Linear->Linear lowering returned nil")
	}
	b3.Output(y3)
	graph3, err := b3.Build()
	if err != nil {
		t.Fatal(err)
	}
	values3 := []float64{1, 2, 3, 4, 5, 6}
	xt3, err := tensor.From(values3, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer xt3.Close()
	got3 := runCompiledGraph(t, graph3, map[compiler.ValueID]any{x3.ID: xt3})
	want3 := eagerChain(t, []forwardModule{fc1, fc2}, values3, []int64{2, 3})
	assertClose(t, "chained linear->linear vs eager", got3, want3)

	// Linear -> SiLU.
	silu, err := nn.NewSiLU("chain-silu")
	if err != nil {
		t.Fatal(err)
	}
	defer silu.Close()
	b4 := NewBuilder("lin-silu")
	x4 := b4.Input(dtype.Float64, []int64{2, 3})
	y4 := b4.Activation(silu, b4.Linear(fc1, x4))
	if y4 == nil {
		t.Fatal("chained Linear->SiLU lowering returned nil")
	}
	b4.Output(y4)
	graph4, err := b4.Build()
	if err != nil {
		t.Fatal(err)
	}
	got4 := runCompiledGraph(t, graph4, map[compiler.ValueID]any{x4.ID: xt3})
	want4 := eagerChain(t, []forwardModule{fc1, silu}, values3, []int64{2, 3})
	assertClose(t, "chained linear->silu vs eager", got4, want4)
}

// Audit T29.2: paritas GELU-tanh float32 terhadap eager (konstanta skalar
// ter-materialisasi sebagai float32 di jalur compiled).
func TestT292GELUTanhFloat32Parity(t *testing.T) {
	layer, err := nn.NewGELUTanh("gelu32")
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	b := NewBuilder("gelu32")
	x := b.Input(dtype.Float32, []int64{3})
	y := b.Activation(layer, x)
	if y == nil {
		t.Fatal("float32 gelu_tanh lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float32{-1, 0.25, 1.5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	nctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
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
	want := readFloats(t, val)
	for i := range want {
		if diff := got[i] - want[i]; diff < -1e-5 || diff > 1e-5 {
			t.Fatalf("float32 gelu_tanh[%d]: got %v want %v", i, got[i], want[i])
		}
	}
}
