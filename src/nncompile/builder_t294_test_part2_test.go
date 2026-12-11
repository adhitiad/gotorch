package nncompile

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T29.4: cancellation di tengah run tidak mengekspos output parsial;
// tensor hasil produksi ditutup, tensor input pemanggil tetap hidup.
func TestT294CancellationMidRun(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	wrap := &t294WrapExecutor{cancel: cancel, cancelAfter: 1}
	values := []float64{1, 2}
	engine, _, xt, _ := t294ManualEngine(t, wrap, values)
	if err := engine.Run(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-run cancel err=%v, want context.Canceled", err)
	}
	if engine.Outputs() != nil {
		t.Fatalf("Outputs()=%v after cancelled run, want nil", engine.Outputs())
	}
	if wrap.produced == nil {
		t.Fatal("wrapper captured no produced tensor")
	}
	if _, err := wrap.produced.Metadata(); err == nil {
		t.Fatal("produced tensor still open after cancelled run")
	}
	if !reflect.DeepEqual(readFloats(t, xt), values) {
		t.Fatal("caller input tensor closed or mutated by cancelled run")
	}
}

// T29.4: error runtime di tengah run juga atomik: output parsial tidak
// terekspos, tensor produksi ditutup, input pemanggil utuh.
func TestT294RuntimeErrorAtomicity(t *testing.T) {
	sentinel := errors.New("t294 sentinel runtime failure")
	wrap := &t294WrapExecutor{failAt: 2, sentinel: sentinel}
	values := []float64{3, 4}
	engine, _, xt, _ := t294ManualEngine(t, wrap, values)
	err := engine.Run(context.Background(), nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("runtime error err=%v, want sentinel", err)
	}
	if engine.Outputs() != nil {
		t.Fatalf("Outputs()=%v after failed run, want nil", engine.Outputs())
	}
	if wrap.produced == nil {
		t.Fatal("wrapper captured no produced tensor")
	}
	if _, err := wrap.produced.Metadata(); err == nil {
		t.Fatal("produced tensor still open after failed run")
	}
	if !reflect.DeepEqual(readFloats(t, xt), values) {
		t.Fatal("caller input tensor closed or mutated by failed run")
	}
}

// T29.4: fallback eager eksplisit — flag jujur pada ketiga jalur:
// sukses compiled (false), lowering gagal backend lalu eager berhasil
// (true), dan graph rusak (false dengan error, bukan klaim sukses).
func TestT294FallbackExplicit(t *testing.T) {
	b := NewBuilder("fallback-sig")
	x := b.Input(dtype.Float64, []int64{3})
	y := b.Sigmoid(x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	values := []float64{-1, 0, 2}
	xt, err := tensor.From(values, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	want := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})

	plainOuts, fellBack, err := compiler.RunCPUWithEagerFallback(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		t.Fatalf("compiled fallback-api err=%v", err)
	}
	if fellBack {
		t.Fatal("plain compiled success reported fellBack=true")
	}
	for _, tv := range plainOuts {
		assertClose(t, "fallback-api plain vs compiled", readFloats(t, tv), want)
		_ = tv.Close()
	}

	// Selector SIMD-only: sigmoid tidak punya coverage SIMD sehingga
	// lowering compiled gagal ErrUnsupportedBackend dan eager mengambil alih.
	simdOnly := compiler.NewKernelSelector(compiler.BackendPreference{compute.BackendSIMD})
	eagerOuts, fellBack, err := compiler.RunCPUWithSelectorAndEagerFallback(context.Background(), graph, simdOnly, 1, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		t.Fatalf("simd-only fallback err=%v", err)
	}
	if !fellBack {
		t.Fatal("simd-only lowering failure did not report fellBack=true")
	}
	for _, tv := range eagerOuts {
		assertClose(t, "fallback eager vs compiled", readFloats(t, tv), want)
		_ = tv.Close()
	}

	// Graph rusak: bukan error fallback-compile, jadi tidak ada klaim sukses.
	bad := compiler.NewGraph("fallback-bad")
	bv, _ := bad.AddValue(dtype.Float64, []int64{2})
	bn, err := bad.AddNode(compiler.OpType("nope"), bv)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bad.AddNode(compiler.OpOutput, bn.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	badOuts, fellBack, err := compiler.RunCPUWithEagerFallback(context.Background(), bad, map[compiler.ValueID]any{bv.ID: xt})
	if err == nil {
		t.Fatal("unknown-op graph unexpectedly succeeded through fallback API")
	}
	if fellBack {
		t.Fatal("unknown-op graph reported fellBack=true")
	}
	if badOuts != nil {
		t.Fatalf("unknown-op outs=%v, want nil", badOuts)
	}
}

type t294SyncWrapExecutor struct {
	inner       compiler.Executor
	cancel      context.CancelFunc
	cancelAfter int32
	calls       atomic.Int32
	mu          sync.Mutex
	produced    []*tensor.Tensor
}

func (e *t294SyncWrapExecutor) Execute(ctx context.Context, step *compiler.ExecutionStep, inputs map[compiler.ValueID]any, outputs map[compiler.ValueID]any) error {
	if err := e.inner.Execute(ctx, step, inputs, outputs); err != nil {
		return err
	}
	e.mu.Lock()
	for _, v := range outputs {
		if tv, ok := v.(*tensor.Tensor); ok {
			e.produced = append(e.produced, tv)
		}
	}
	e.mu.Unlock()
	if e.cancelAfter > 0 && e.calls.Add(1) >= e.cancelAfter && e.cancel != nil {
		e.cancel()
	}
	return nil
}

// T29.4 lanjutan: cancellation di tengah RunParallel juga atomik —
// tidak ada output terekspos, semua tensor produksi segrup ditutup,
// input pemanggil utuh.
func TestT294ParallelCancellationAtomicity(t *testing.T) {
	layer := mustLinear(t, "fc", 4, 4, dtype.Float64, true)
	b := NewBuilder("parallel-cancel")
	x := b.Input(dtype.Float64, []int64{2, 4})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	plan, err := compiler.LowerGraph(graph, compiler.NewKernelSelector(nil), 4)
	if err != nil {
		t.Fatal(err)
	}
	exec, err := compiler.NewDefaultCPUExecutor(plan)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = exec.Close() })
	if err := exec.LoadConstants(graph); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	wrap := &t294SyncWrapExecutor{inner: exec, cancel: cancel, cancelAfter: 1}
	engine := compiler.NewExecutionEngine(plan, wrap)
	values := patternValues(8)
	xt, err := tensor.From(values, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	engine.SetInputValue(x.ID, xt)

	if err := engine.RunParallel(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("parallel cancel err=%v, want context.Canceled", err)
	}
	if engine.Outputs() != nil {
		t.Fatalf("Outputs()=%v after cancelled parallel run, want nil", engine.Outputs())
	}
	wrap.mu.Lock()
	produced := append([]*tensor.Tensor(nil), wrap.produced...)
	wrap.mu.Unlock()
	if len(produced) == 0 {
		t.Fatal("wrapper captured no produced tensors")
	}
	for i, tv := range produced {
		if _, err := tv.Metadata(); err == nil {
			t.Fatalf("produced tensor %d still open after cancelled parallel run", i)
		}
	}
	if !reflect.DeepEqual(readFloats(t, xt), values) {
		t.Fatal("caller input tensor closed or mutated by cancelled parallel run")
	}
}

// T29.4 lanjutan: engine yang sama dipakai ulang — run gagal sesudah
// run sukses tidak menimpa/menutup hasil run sukses terakhir (kontrak
// Outputs adalah run sukses terakhir yang utuh, bukan parsial), dan
// tensor produksi run gagal tetap ditutup.
func TestT294EngineRerunFailureKeepsLastSuccess(t *testing.T) {
	wrap := &t294WrapExecutor{}
	values := []float64{1, 2}
	engine, graph, xt, _ := t294ManualEngine(t, wrap, values)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	outs1 := engine.Outputs()
	// Pilih deterministik tensor output graph (bukan sembarang entri
	// map): entri konstanta pada executor yang sama dipakai bersama
	// antar-run dan memang ditutup oleh jalur gagal, sedangkan tensor
	// output yang dialokasikan per run adalah kontrak last-success.
	var keptID compiler.ValueID
	for _, n := range graph.Nodes() {
		if n.Op == compiler.OpOutput && len(n.Inputs) > 0 {
			keptID = n.Inputs[0].ID
		}
	}
	kept, ok := outs1[keptID].(*tensor.Tensor)
	if !ok || kept == nil {
		t.Fatalf("graph output tensor %d missing from first run outputs", keptID)
	}
	keptVals := readFloats(t, kept)

	sentinel := errors.New("t294 rerun sentinel")
	wrap.sentinel = sentinel
	wrap.failAt = wrap.calls + 2
	if err := engine.Run(context.Background(), nil); !errors.Is(err, sentinel) {
		t.Fatalf("rerun err=%v, want sentinel", err)
	}
	if wrap.produced == nil {
		t.Fatal("wrapper captured no tensor from failed rerun")
	}
	if _, err := wrap.produced.Metadata(); err == nil {
		t.Fatal("failed rerun produced tensor still open")
	}
	outsAfter := engine.Outputs()
	if outsAfter == nil {
		t.Fatal("Outputs() nil after failed rerun; want last-success map")
	}
	after, ok := outsAfter[keptID].(*tensor.Tensor)
	if !ok || after != kept {
		t.Fatalf("Outputs()[%d] changed after failed rerun", keptID)
	}
	if !reflect.DeepEqual(readFloats(t, after), keptVals) {
		t.Fatal("last-success tensor values changed by failed rerun")
	}
	if !reflect.DeepEqual(readFloats(t, xt), values) {
		t.Fatal("input tensor closed or mutated across reruns")
	}
}

// T29.4 lanjutan: bila lowering compiled gagal dengan error backend
// DAN eager juga gagal, flag melaporkan fallback telah ditempuh
// (true) tetapi outputs tetap nil dan error membungkus kegagalan —
// tidak ada klaim sukses diam-diam.
func TestT294FallbackEagerFailureReportsAttempt(t *testing.T) {
	b := NewBuilder("fallback-eager-fail")
	x := b.Input(dtype.Float64, []int64{3})
	y := b.Sigmoid(x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	// Shape runtime salah ([4] untuk graph [3]) membuat eager gagal
	// sesudah lowering compiled gagal pada selector SIMD-only.
	wrong, err := tensor.From([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer wrong.Close()
	simdOnly := compiler.NewKernelSelector(compiler.BackendPreference{compute.BackendSIMD})
	outs, fellBack, err := compiler.RunCPUWithSelectorAndEagerFallback(context.Background(), graph, simdOnly, 1, map[compiler.ValueID]any{x.ID: wrong})
	if err == nil {
		t.Fatal("expected combined failure")
	}
	if outs != nil {
		t.Fatalf("outs=%v, want nil", outs)
	}
	if !fellBack {
		t.Fatal("fellBack=false; eager path was attempted and must be reported")
	}
	if _, merr := wrong.Metadata(); merr != nil {
		t.Fatalf("caller input closed after failed fallback: %v", merr)
	}
}
