package compiler

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// eventFailOnOpExecutor gagal pada op tertentu; step sukses lain didelegasikan
// ke executor berikut dan tensor pertama yang diproduksi dicapture untuk tes
// kepemilikan. Graf yang dipakai berantai (satu step in-flight pada satu
// waktu), sehingga penulisan captured terserialisasi (pola failAfterFirstExecutor).
type eventFailOnOpExecutor struct {
	next     Executor
	failOp   OpType
	captured *tensor.Tensor
}

func (e *eventFailOnOpExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if step.Op == e.failOp {
		return errors.New("boom")
	}
	if err := e.next.Execute(ctx, step, inputs, outputs); err != nil {
		return err
	}
	if e.captured == nil {
		for _, v := range outputs {
			if tt, ok := v.(*tensor.Tensor); ok {
				e.captured = tt
				break
			}
		}
	}
	return nil
}

// eventCancelExecutor membatalkan context induk saat pertama kali melihat
// OpAdd (satu-satunya step Add pada graf, jadi fired tidak pernah diraces).
type eventCancelExecutor struct {
	next   Executor
	cancel context.CancelFunc
	fired  bool
}

func (e *eventCancelExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if step.Op == OpAdd && !e.fired {
		e.fired = true
		e.cancel()
	}
	return e.next.Execute(ctx, step, inputs, outputs)
}

// buildEventParityGraph: x,y -> (Add(x,y), Sigmoid(x)) -> Mul -> Output.
// Add dan Sigmoid independen (dapat paralel), Mul menyatukan keduanya.
func buildEventParityGraph(t *testing.T) (*Graph, *Value, *Value) {
	t.Helper()
	g := NewGraph("event-parity")
	x, err := g.AddValue(dtype.Float32, []int64{4})
	if err != nil {
		t.Fatalf("AddValue x: %v", err)
	}
	y, err := g.AddValue(dtype.Float32, []int64{4})
	if err != nil {
		t.Fatalf("AddValue y: %v", err)
	}
	sum, err := g.AddNode(OpAdd, x, y)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	sig, err := g.AddNode(OpSigmoid, x)
	if err != nil {
		t.Fatalf("AddNode sigmoid: %v", err)
	}
	gated, err := g.AddNode(OpMul, sum.Outputs[0], sig.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, gated.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g, x, y
}

// TestEventDrivenParityWithSerialAndWave membuktikan ketiga mode eksekusi
// (serial, wave, event-driven) menghasilkan nilai identik pada graf paralel
// nyata dengan CPUExecutor, dan cocok dengan nilai acuan float64 tangan.
func TestEventDrivenParityWithSerialAndWave(t *testing.T) {
	g, x, y := buildEventParityGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 4)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()

	xs := []float32{-2, -0.5, 0.5, 2}
	ys := []float32{1, 2, 0.5, -1}
	var outValueID ValueID
	for _, s := range plan.Steps() {
		if s.Op == OpOutput {
			outValueID = s.Outputs[0]
		}
	}

	runMode := func(mode string) []float32 {
		t.Helper()
		exec, err := NewCPUExecutor(plan, registry)
		if err != nil {
			t.Fatalf("%s: NewCPUExecutor: %v", mode, err)
		}
		engine := NewExecutionEngine(plan, exec)
		tx, err := tensor.From[float32](xs, 4)
		if err != nil {
			t.Fatalf("%s: tensor.From x: %v", mode, err)
		}
		ty, err := tensor.From[float32](ys, 4)
		if err != nil {
			t.Fatalf("%s: tensor.From y: %v", mode, err)
		}
		engine.SetInputValue(x.ID, tx)
		engine.SetInputValue(y.ID, ty)
		var runErr error
		switch mode {
		case "serial":
			runErr = engine.Run(context.Background(), nil)
		case "wave":
			runErr = engine.RunParallel(context.Background(), nil)
		case "event":
			runErr = engine.RunParallelEventDriven(context.Background(), nil)
		default:
			t.Fatalf("mode tidak dikenal: %s", mode)
		}
		if runErr != nil {
			t.Fatalf("%s: run: %v", mode, runErr)
		}
		tt, ok := engine.Outputs()[outValueID].(*tensor.Tensor)
		if !ok {
			t.Fatalf("%s: tidak ada tensor output", mode)
		}
		vals, err := tensor.Read[float32](tt)
		if err != nil {
			t.Fatalf("%s: read output: %v", mode, err)
		}
		return vals
	}

	baseline := runMode("serial")
	// Acuan tangan: (x+y) * sigmoid(x) dalam float64.
	want := make([]float32, 4)
	for i := range xs {
		s := 1.0 / (1.0 + math.Exp(float64(-xs[i])))
		want[i] = float32((float64(xs[i]) + float64(ys[i])) * s)
	}
	for i := range baseline {
		if !approxEqual(baseline[i], want[i]) {
			t.Fatalf("serial[%d] = %v, want %v", i, baseline[i], want[i])
		}
	}
	for _, mode := range []string{"wave", "event"} {
		got := runMode(mode)
		if len(got) != len(baseline) {
			t.Fatalf("%s: len = %d, want %d", mode, len(got), len(baseline))
		}
		for i := range got {
			// Kernel sama + input sama => hasil harus bit-identik.
			if got[i] != baseline[i] {
				t.Fatalf("%s[%d] = %v, want %v (harus identik dengan serial)", mode, i, got[i], baseline[i])
			}
		}
	}
}

// TestEventDrivenFailureClosesProducedTensors membuktikan jalur gagal
// event-driven menutup tensor intermediate produksi step yang berhasil dan
// tidak menyentuh tensor input pemanggil (paritas dengan regresi serial/wave).
func TestEventDrivenFailureClosesProducedTensors(t *testing.T) {
	g, x, y := buildT59AddMulGraph(t, false)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	cpuExec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	wrapped := &eventFailOnOpExecutor{next: cpuExec, failOp: OpMul}
	engine := NewExecutionEngine(plan, wrapped)
	tx := tensorFloat32(t, 2, 2)
	defer tx.Close()
	ty := tensorFloat32(t, 3, 3)
	defer ty.Close()
	engine.SetInputValue(x.ID, tx)
	engine.SetInputValue(y.ID, ty)

	runErr := engine.RunParallelEventDriven(context.Background(), nil)
	if runErr == nil || !strings.Contains(runErr.Error(), "boom") {
		t.Fatalf("run err = %v, want error berisi boom", runErr)
	}
	if wrapped.captured == nil {
		t.Fatal("wrapper tidak menangkap tensor step pertama")
	}
	if _, err := tensor.Read[float32](wrapped.captured); err == nil {
		t.Fatal("tensor intermediate harus ditutup setelah run gagal")
	}
	if _, err := tensor.Read[float32](tx); err != nil {
		t.Fatalf("tensor input pemanggil harus tetap terbuka: %v", err)
	}
	if _, err := tensor.Read[float32](ty); err != nil {
		t.Fatalf("tensor input pemanggil harus tetap terbuka: %v", err)
	}
}

// TestEventDrivenCancellation membuktikan pembatalan induk di tengah run
// mengembalikan context.Canceled (bukan error natural) pada event-driven.
func TestEventDrivenCancellation(t *testing.T) {
	g, x, y := buildT59AddMulGraph(t, false)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	cpuExec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	wrapped := &eventCancelExecutor{next: cpuExec, cancel: cancel}
	engine := NewExecutionEngine(plan, wrapped)
	tx := tensorFloat32(t, 2, 2)
	defer tx.Close()
	ty := tensorFloat32(t, 3, 3)
	defer ty.Close()
	engine.SetInputValue(x.ID, tx)
	engine.SetInputValue(y.ID, ty)

	runErr := engine.RunParallelEventDriven(ctx, nil)
	if !errors.Is(runErr, context.Canceled) {
		t.Fatalf("run err = %v, want context.Canceled", runErr)
	}
}
