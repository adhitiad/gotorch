package compiler

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// partialOutputExecutor adalah executor uji yang menghasilkan tensor nyata
// untuk output tiap step, lalu sengaja gagal SETELAH menulis output parsial
// pada failOp. Ini mensimulasikan executor yang "lalai" meninggalkan tensor di
// peta outputs saat gagal; engine wajib menutupnya secara deterministik
// (executor ownership hardening), bukan hanya mengandalkan disiplin executor.
type partialOutputExecutor struct {
	failOp   OpType
	produced map[ValueID]*tensor.Tensor
}

func (x *partialOutputExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	outID := step.Outputs[0]
	tt, err := tensor.From[float64]([]float64{1, 2}, 2)
	if err != nil {
		return err
	}
	outputs[outID] = tt
	x.produced[outID] = tt
	if step.Op == x.failOp {
		return errors.New("injected failure after writing partial output")
	}
	return nil
}

// TestEngineFailureClosesPartialOutputs membuktikan jalur gagal engine serial
// menutup tensor intermediate (step sebelumnya) DAN tensor parsial yang
// ditinggalkan step yang gagal, sementara tensor input pemanggil tetap terbuka
// dan tak berubah. Tanpa hardening, tensor parsial step yang gagal bocor.
func TestEngineFailureClosesPartialOutputs(t *testing.T) {
	// graph: a -> add(a,a)=b -> mul(b,b)=c -> output(c)
	g := NewGraph("ownership-partial")
	a, err := g.AddValue(dtype.Float64, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	add, err := g.AddNode(OpAdd, a, a)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	mm, err := g.AddNode(OpMul, add.Outputs[0], add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	plan, err := NewExecutionPlan(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	ex := &partialOutputExecutor{failOp: OpMul, produced: map[ValueID]*tensor.Tensor{}}
	engine := NewExecutionEngine(plan, ex)

	ta, err := tensor.From[float64]([]float64{7, 8}, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	engine.SetInputValue(a.ID, ta)

	runErr := engine.Run(context.Background(), nil)
	if runErr == nil {
		t.Fatal("Run dengan executor yang gagal harus mengembalikan error")
	}

	// Input pemanggil tetap terbuka dan tidak berubah.
	if !ta.Valid() {
		t.Fatal("input pemanggil ditutup oleh jalur gagal engine")
	}
	gotA, rerr := tensor.Read[float64](ta)
	if rerr != nil {
		t.Fatalf("input pemanggil tidak terbaca: %v", rerr)
	}
	if !reflect.DeepEqual(gotA, []float64{7, 8}) {
		t.Fatalf("input pemanggil berubah: %v", gotA)
	}

	// Tensor intermediate (output add) dan output parsial step gagal (output
	// mul) keduanya harus tertutup secara deterministik.
	tB := ex.produced[add.Outputs[0].ID]
	tC := ex.produced[mm.Outputs[0].ID]
	if tB == nil || tC == nil {
		t.Fatalf("executor tidak mencatat tensor: b=%v c=%v", tB, tC)
	}
	if tB.Valid() {
		t.Fatal("tensor intermediate (output add) tidak ditutup pada jalur gagal")
	}
	if tC.Valid() {
		t.Fatal("output parsial dari step yang gagal tidak ditutup (regresi ownership hardening)")
	}
}

// TestBatchedMatMulFallbackOwnership memverifikasi jalur eksekusi matmul
// batched (yang jatuh ke kernel reference karena BLAS hanya rank-2) melalui
// RunCPU: hasil benar dan kepemilikan terjaga — tensor input pemanggil tetap
// terbuka/tak berubah dan tensor output tetap terbuka sesudah eksekusi.
func TestBatchedMatMulFallbackOwnership(t *testing.T) {
	g := NewGraph("batched-matmul-ownership")
	a, err := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	mm, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	valsA := []float64{1, 0, 0, 1, 1, 2, 3, 4}
	valsB := []float64{1, 1, 1, 1}
	ta, err := tensor.From[float32](f32s(valsA), 2, 2, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32](f32s(valsB), 2, 2)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()

	outs, err := RunCPU(context.Background(), g, map[ValueID]any{a.ID: ta, b.ID: tb})
	if err != nil {
		t.Fatalf("RunCPU batched matmul: %v", err)
	}
	out := firstOutputTensor(t, outs)
	want, err := tensor.From[float32](f32s([]float64{1, 1, 1, 1, 3, 3, 7, 7}), 2, 2, 2)
	if err != nil {
		t.Fatalf("tensor want: %v", err)
	}
	defer want.Close()
	assertTensorClose(t, out, want, 1e-5)

	// Kepemilikan: input pemanggil terbuka + tak berubah; output terbuka.
	if !ta.Valid() || !tb.Valid() {
		t.Fatal("input pemanggil ditutup oleh RunCPU batched matmul")
	}
	gotA, _ := tensor.Read[float32](ta)
	if !reflect.DeepEqual(gotA, f32s(valsA)) {
		t.Fatalf("input a berubah: %v", gotA)
	}
	gotB, _ := tensor.Read[float32](tb)
	if !reflect.DeepEqual(gotB, f32s(valsB)) {
		t.Fatalf("input b berubah: %v", gotB)
	}
	if !out.Valid() {
		t.Fatal("tensor output ditutup RunCPU (seharusnya ownership pemanggil)")
	}
}
