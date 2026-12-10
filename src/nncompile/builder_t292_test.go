package nncompile

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// forwardModule adalah permukaan Forward eager bersama semua layer yang
// didukung lowering T29.2.
type forwardModule interface {
	Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error)
}

func eagerModule(t *testing.T, m forwardModule, values []float64, shape []int64) []float64 {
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
	xv, err := tape.NewVariable(xt, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(nctx, xv)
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

func runCompiledGraph(t *testing.T, graph *compiler.Graph, inputs map[compiler.ValueID]any) []float64 {
	t.Helper()
	outs, err := compiler.RunCPU(context.Background(), graph, inputs)
	if err != nil {
		t.Fatal(err)
	}
	var got []float64
	for _, tval := range outs {
		got = readFloats(t, tval)
		_ = tval.Close()
	}
	return got
}

func mustConv(t *testing.T, name string, cfg nn.Conv2DConfig) *nn.Conv2D {
	t.Helper()
	layer, err := nn.NewConv2D(name, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = layer.Close() })
	return layer
}

func patternValues(n int) []float64 {
	values := make([]float64, n)
	for i := range values {
		values[i] = float64(i)*0.3 - 2.0
	}
	return values
}

// T29.2: semua aktivasi di matriks dukungan memiliki paritas terhadap
// eksekusi eager — node IR langsung (relu/sigmoid/tanh) maupun komposisi
// eksak (silu, gelu_tanh). GELU exact (erf) ditolak eksplisit.
func TestT292ActivationParity(t *testing.T) {
	ctors := map[string]func(string) (*nn.Activation, error){
		"relu":      nn.NewReLU,
		"sigmoid":   nn.NewSigmoid,
		"tanh":      nn.NewTanh,
		"silu":      nn.NewSiLU,
		"gelu_tanh": nn.NewGELUTanh,
	}
	values := []float64{-2, -0.5, 0, 0.7, 3}
	for name, ctor := range ctors {
		t.Run(name, func(t *testing.T) {
			layer, err := ctor(name)
			if err != nil {
				t.Fatal(err)
			}
			defer layer.Close()
			b := NewBuilder("act-" + name)
			x := b.Input(dtype.Float64, []int64{5})
			y := b.Activation(layer, x)
			if y == nil {
				t.Fatalf("activation %s lowering returned nil", name)
			}
			b.Output(y)
			graph, err := b.Build()
			if err != nil {
				t.Fatal(err)
			}
			xt, err := tensor.From(values, 5)
			if err != nil {
				t.Fatal(err)
			}
			defer xt.Close()
			got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
			want := eagerModule(t, layer, values, []int64{5})
			assertClose(t, "compiled "+name+" vs eager", got, want)
		})
	}

	// GELU exact (erf) tidak punya kernel IR: penolakan eksplisit.
	gelu, err := nn.NewGELU("gelu-exact")
	if err != nil {
		t.Fatal(err)
	}
	defer gelu.Close()
	b := NewBuilder("gelu-exact")
	x := b.Input(dtype.Float64, []int64{5})
	if v := b.Activation(gelu, x); v != nil {
		t.Fatal("GELU exact lowering accepted without erf kernel")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GELU exact Build err=%v want ErrUnsupportedOperation", err)
	}
}

// T29.2: paritas aktivasi juga berlaku pada float32 (dalam toleransi
// dtype), tanpa promosi diam-diam di waktu lowering.
func TestT292ActivationParityFloat32(t *testing.T) {
	layer, err := nn.NewTanh("tanh32")
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	b := NewBuilder("tanh32")
	x := b.Input(dtype.Float32, []int64{3})
	y := b.Activation(layer, x)
	if y == nil {
		t.Fatal("float32 tanh lowering returned nil")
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
		if diff := got[i] - want[i]; diff < -1e-6 || diff > 1e-6 {
			t.Fatalf("float32 tanh[%d]: got %v want %v", i, got[i], want[i])
		}
	}
}

// T29.2: Conv2D dengan bias — lowering conv2d + reshape bias + add —
// memiliki paritas terhadap eager, termasuk stride/padding.
func TestT292Conv2DWithBiasParity(t *testing.T) {
	layer := mustConv(t, "conv", nn.Conv2DConfig{
		InChannels: 2, OutChannels: 3, KernelH: 3, KernelW: 3,
		Stride: 2, Padding: 1, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(11),
	})
	b := NewBuilder("conv-bias")
	x := b.Input(dtype.Float64, []int64{1, 2, 4, 4})
	y := b.Conv2D(layer, x)
	if y == nil {
		t.Fatal("Conv2D lowering returned nil")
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
	want := eagerModule(t, layer, values, []int64{1, 2, 4, 4})
	assertClose(t, "compiled conv2d+bias vs eager", got, want)
}

// T29.2: Conv2D tanpa bias dan penolakan konfigurasi di luar kontrak
// (rank input bukan 4, channel tidak cocok).
func TestT292Conv2DNoBiasAndRejects(t *testing.T) {
	layer := mustConv(t, "conv", nn.Conv2DConfig{
		InChannels: 2, OutChannels: 2, KernelH: 2, KernelW: 2,
		Stride: 1, Padding: 0, DType: dtype.Float64, Bias: false, RNG: nn.NewRNG(5),
	})
	b := NewBuilder("conv-nobias")
	x := b.Input(dtype.Float64, []int64{2, 2, 3, 3})
	y := b.Conv2D(layer, x)
	if y == nil {
		t.Fatal("Conv2D no-bias lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	values := patternValues(36)
	xt, err := tensor.From(values, 2, 2, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	want := eagerModule(t, layer, values, []int64{2, 2, 3, 3})
	assertClose(t, "compiled conv2d no-bias vs eager", got, want)

	bad := NewBuilder("conv-bad-rank")
	xb := bad.Input(dtype.Float64, []int64{2, 3, 3})
	if v := bad.Conv2D(layer, xb); v != nil {
		t.Fatal("rank-3 conv2d input accepted")
	}
	if _, err := bad.Build(); err == nil {
		t.Fatal("Build succeeded for rank-3 conv2d input")
	}

	bad2 := NewBuilder("conv-bad-channels")
	xc := bad2.Input(dtype.Float64, []int64{1, 3, 3, 3})
	if v := bad2.Conv2D(layer, xc); v != nil {
		t.Fatal("channel-mismatched conv2d input accepted")
	}
	if _, err := bad2.Build(); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("channel mismatch Build err=%v want ErrInvalidShape", err)
	}
}

// T29.2: kontrak Dropout — identitas persis pada mode eval dan pada
// probabilitas 0 (termasuk mode latih); mode latih dengan probabilitas
// > 0 ditolak karena masker RNG per-forward tidak dapat direplikasi
// graph statis.
func TestT292DropoutContract(t *testing.T) {
	values := []float64{-1, 0.5, 2, 3}
	build := func(t *testing.T, layer *nn.Dropout) (*compiler.Graph, *compiler.Value) {
		t.Helper()
		b := NewBuilder("dropout")
		x := b.Input(dtype.Float64, []int64{4})
		y := b.Dropout(layer, x)
		if y == nil {
			t.Fatal("Dropout lowering returned nil")
		}
		b.Output(y)
		graph, err := b.Build()
		if err != nil {
			t.Fatal(err)
		}
		return graph, x
	}

	drop, err := nn.NewDropout("drop", nn.DropoutConfig{Probability: 0.5, RNG: nn.NewRNG(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer drop.Close()
	drop.Train(false)
	graph, x := build(t, drop)
	xt, err := tensor.From(values, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	// Output dropout identitas mengalias tensor input (seperti eager yang
	// mengembalikan variabel input itu sendiri), jadi run ini tidak
	// menutupnya; kepemilikan tetap pada xt di atas.
	runDrop := func(g *compiler.Graph, xv *compiler.Value) []float64 {
		outs, err := compiler.RunCPU(context.Background(), g, map[compiler.ValueID]any{xv.ID: xt})
		if err != nil {
			t.Fatal(err)
		}
		var got []float64
		for _, tval := range outs {
			got = readFloats(t, tval)
		}
		return got
	}
	got := runDrop(graph, x)
	want := eagerModule(t, drop, values, []int64{4})
	assertClose(t, "compiled dropout eval vs eager", got, want)
	assertClose(t, "compiled dropout eval is identity", got, values)

	drop.Train(true)
	b := NewBuilder("dropout-train")
	xtrain := b.Input(dtype.Float64, []int64{4})
	if v := b.Dropout(drop, xtrain); v != nil {
		t.Fatal("training-mode dropout lowering accepted")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("training dropout Build err=%v want ErrUnsupportedOperation", err)
	}

	zero, err := nn.NewDropout("drop0", nn.DropoutConfig{Probability: 0})
	if err != nil {
		t.Fatal(err)
	}
	defer zero.Close()
	zero.Train(true)
	graph0, x0 := build(t, zero)
	got0 := runDrop(graph0, x0)
	assertClose(t, "compiled dropout p=0 train is identity", got0, values)
}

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
