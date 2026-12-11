package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// buildSlotReuseGraph membangun rantai a,b -> v1=add -> v2=mul(v1,a) ->
// v3=sub(v2,b) -> v4=mul(v3,a) -> v5=sub(v4,b) -> v6=mul(v5,a) -> output.
// Setiap value mati tepat setelah producer value berikutnya berjalan, dan
// producer berikutnya bergantung transitif pada consumer itu, sehingga
// MemoryPlan mengizinkan slot dipakai ulang bergiliran (v3/v5 mewarisi slot
// v1; v4 mewarisi slot v2). Rantai yang cukup panjang juga membuat hemat
// reuse melebihi biaya template sehingga gerbang profitabilitas aktif.
func buildSlotReuseGraph(t *testing.T) (g *Graph, aID, bID, v1ID, v2ID, v3ID, v5ID, outID ValueID) {
	t.Helper()
	g = NewGraph("slot-reuse")
	mkVal := func() *Value {
		v, err := g.AddValue(dtype.Float64, []int64{4})
		if err != nil {
			t.Fatalf("AddValue: %v", err)
		}
		return v
	}
	mkNode := func(op OpType, inputs ...*Value) *Node {
		n, err := g.AddNode(op, inputs...)
		if err != nil {
			t.Fatalf("AddNode %s: %v", op, err)
		}
		return n
	}
	a, b := mkVal(), mkVal()
	v1 := mkNode(OpAdd, a, b).Outputs[0]
	v2 := mkNode(OpMul, v1, a).Outputs[0]
	v3 := mkNode(OpSub, v2, b).Outputs[0]
	v4 := mkNode(OpMul, v3, a).Outputs[0]
	v5 := mkNode(OpSub, v4, b).Outputs[0]
	v6 := mkNode(OpMul, v5, a).Outputs[0]
	out := mkNode(OpOutput, v6)
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g, a.ID, b.ID, v1.ID, v2.ID, v3.ID, v5.ID, out.Outputs[0].ID
}

func slotReuseInputs(t *testing.T) (a, b *tensor.Tensor) {
	t.Helper()
	a, err := tensor.From([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	b, err = tensor.From([]float64{10, 50, 30, 40}, 4)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	return a, b
}

// a=[1,2,3,4], b=[10,50,30,40]: v1=[11,52,33,44], v2=v1*a=[11,104,99,176],
// v3=v2-b=[1,54,69,136], v4=v3*a=[1,108,207,544], v5=v4-b=[-9,58,177,504],
// out=v6=v5*a=[-9,116,531,2016].
var slotReuseWant = []float64{-9, 116, 531, 2016}
var slotReuseV5 = []float64{-9, 58, 177, 504}

func readF64(t *testing.T, tn *tensor.Tensor) []float64 {
	t.Helper()
	got, err := tensor.Read[float64](tn)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	return got
}

func assertF64Equal(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d (%v)", label, len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d]=%v, want %v (got %v)", label, i, got[i], want[i], got)
		}
	}
}

// TestSlotReuseExecutorParityAndLease menjalankan graph lewat executor dengan
// MemoryPlan terlampir dan membuktikan: (1) hasil identik dengan hitungan
// tangan, (2) lease slot benar-benar terjadi untuk v3 pada slot v1 dan bebas
// setelah consumer terakhirnya selesai, (3) input pemanggil tidak tertimpa,
// (4) aliasing intermediate yang terdokumentasi (handle v1 di Outputs kini
// membaca data v3 karena storage yang sama).
func TestSlotReuseExecutorParityAndLease(t *testing.T) {
	g, aID, bID, v1ID, _, v3ID, v5ID, outID := buildSlotReuseGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	memPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	slotV1 := memPlan.AllocatorID(v1ID)
	if slotV1 < 0 || memPlan.AllocatorID(v3ID) != slotV1 {
		t.Fatalf("prasyarat planner: AllocatorID v1=%d v3=%d, want sama (reuse terencana)",
			slotV1, memPlan.AllocatorID(v3ID))
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	defer exec.Close()
	if _, err := exec.WithMemoryPlan(memPlan); err != nil {
		t.Fatalf("WithMemoryPlan: %v", err)
	}
	a, b := slotReuseInputs(t)
	defer a.Close()
	defer b.Close()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(aID, a)
	engine.SetInputValue(bID, b)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("Run: %v", err)
	}

	out, ok := engine.Outputs()[outID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("output %d bukan *tensor.Tensor", outID)
	}
	assertF64Equal(t, "output", readF64(t, out), slotReuseWant)
	assertF64Equal(t, "input a tak tertimpa", readF64(t, a), []float64{1, 2, 3, 4})
	assertF64Equal(t, "input b tak tertimpa", readF64(t, b), []float64{10, 50, 30, 40})

	snap, ok := exec.slotSnapshot(slotV1)
	if !ok {
		t.Fatalf("slot %d tidak ada di pool executor", slotV1)
	}
	if snap.capacityBytes < 32 || snap.lastValue != v5ID || snap.busy {
		t.Fatalf("slot snapshot=%+v, want kapasitas>=32 lastValue=v5(%d) busy=false", snap, v5ID)
	}

	// Aliasing intermediate yang didokumentasikan: handle v1, v3, dan v5 di
	// Outputs menunjuk storage pool yang sama secara bergiliran; ketiganya
	// kini membaca data v5 (penyewa terakhir slot itu).
	v1Handle, ok := engine.Outputs()[v1ID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("intermediate v1 bukan *tensor.Tensor")
	}
	v3Handle, ok := engine.Outputs()[v3ID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("intermediate v3 bukan *tensor.Tensor")
	}
	if v1Handle == v3Handle {
		t.Fatalf("handle v1 dan v3 adalah pointer yang sama; reuse harus memakai handle independen")
	}
	assertF64Equal(t, "v3 teralias penyewa terakhir slot (terdokumentasi)", readF64(t, v3Handle), slotReuseV5)
	assertF64Equal(t, "v1 teralias penyewa terakhir slot (terdokumentasi)", readF64(t, v1Handle), slotReuseV5)
	if out == v3Handle {
		t.Fatalf("output graph berbagi handle dengan intermediate hasil lease")
	}
}

// TestSlotReuseLeaseGating menguji penolakan lease secara unit: slot yang
// sedang terpakai menolak lease lain, lease bebas lagi setelah consumer
// terakhir dicatat selesai, dan value output graph tidak pernah disewa.
func TestSlotReuseLeaseGating(t *testing.T) {
	g, _, _, v1ID, _, v3ID, _, outID := buildSlotReuseGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	memPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	defer exec.Close()
	if _, err := exec.WithMemoryPlan(memPlan); err != nil {
		t.Fatalf("WithMemoryPlan: %v", err)
	}

	stepByOutput := make(map[ValueID]*ExecutionStep)
	steps := plan.Steps()
	for i := range steps {
		if len(steps[i].Outputs) == 1 {
			stepByOutput[steps[i].Outputs[0]] = &steps[i]
		}
	}
	leasedV1, ok := exec.leaseOutput(stepByOutput[v1ID], v1ID)
	if !ok {
		t.Fatalf("lease v1 ditolak, want diterima")
	}
	defer leasedV1.Close()

	if _, ok := exec.leaseOutput(stepByOutput[v3ID], v3ID); ok {
		t.Fatalf("lease v3 diterima saat slot v1 masih terpakai, want ditolak")
	}

	// Consumer terakhir v1 adalah step producer v2 (mul). Setelah step itu
	// dicatat selesai, slot bebas dan lease v3 diterima.
	var v2Step *ExecutionStep
	for i := range steps {
		if steps[i].Op == OpMul {
			v2Step = &steps[i]
			break
		}
	}
	// Step mul pertama belum tentu producer v2 bila urutan berubah; cari
	// step yang inputnya memuat v1.
	for i := range steps {
		for _, in := range steps[i].Inputs {
			if in == v1ID {
				v2Step = &steps[i]
			}
		}
	}
	if v2Step == nil {
		t.Fatalf("step consumer v1 tidak ditemukan")
	}
	exec.noteStepConsumed(v2Step)
	leasedV3, ok := exec.leaseOutput(stepByOutput[v3ID], v3ID)
	if !ok {
		t.Fatalf("lease v3 ditolak setelah consumer v1 selesai, want diterima")
	}
	defer leasedV3.Close()

	// Value output graph (input OpOutput dilacak ke output value-nya lewat
	// step producer v4) tidak pernah disewa: uji pada value output plan.
	outProducer := stepByOutput[outID]
	if outProducer != nil {
		// outID adalah value passthrough OpOutput; producer step-nya adalah
		// OpOutput itu sendiri, dan lease untuk output value-nya harus
		// ditolak tanpa memandang backend.
		if _, ok := exec.leaseOutput(outProducer, outID); ok {
			t.Fatalf("lease untuk value output graph diterima, want ditolak")
		}
	}
}

// TestSlotReuseFailureThenRetry membuktikan run yang gagal (konteks batal di
// awal) tidak meracuni pool: executor yang sama menjalankan run berikutnya
// dengan benar, dan output yang gagal tetap nil.
func TestSlotReuseFailureThenRetry(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	memPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	defer exec.Close()
	if _, err := exec.WithMemoryPlan(memPlan); err != nil {
		t.Fatalf("WithMemoryPlan: %v", err)
	}
	a, b := slotReuseInputs(t)
	defer a.Close()
	defer b.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(aID, a)
	engine.SetInputValue(bID, b)
	if err := engine.Run(ctx, nil); err == nil {
		t.Fatalf("Run dengan konteks batal harus gagal")
	}
	if engine.Outputs() != nil {
		t.Fatalf("Outputs setelah gagal harus nil, got %v", engine.Outputs())
	}

	retry := NewExecutionEngine(plan, exec)
	retry.SetInputValue(aID, a)
	retry.SetInputValue(bID, b)
	if err := retry.Run(context.Background(), nil); err != nil {
		t.Fatalf("retry Run: %v", err)
	}
	out, ok := retry.Outputs()[outID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("output retry bukan *tensor.Tensor")
	}
	assertF64Equal(t, "output retry", readF64(t, out), slotReuseWant)
}

// TestSlotReuseSessionParallel membuktikan jalur Session (yang melampirkan
// MemoryPlan dari Compile) menghasilkan output identik pada mode serial dan
// paralel, output run pertama tidak berubah oleh run kedua, dan input tidak
// tertimpa.
func TestSlotReuseSessionParallel(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)

	run := func(t *testing.T, cfg SessionConfig, values func() (a, b *tensor.Tensor)) *tensor.Tensor {
		t.Helper()
		session := NewSession(cfg)
		if err := session.Start(context.Background()); err != nil {
			t.Fatalf("Session.Start: %v", err)
		}
		defer session.Close()
		compiled, err := session.Compile(context.Background(), g)
		if err != nil {
			t.Fatalf("Session.Compile: %v", err)
		}
		a, b := values()
		defer a.Close()
		defer b.Close()
		outs, _, err := session.Run(context.Background(), compiled, map[ValueID]any{aID: a, bID: b})
		if err != nil {
			t.Fatalf("Session.Run: %v", err)
		}
		out := outs[outID]
		if out == nil {
			t.Fatalf("output %d hilang dari Session.Run", outID)
		}
		return out
	}

	makeInputs := func() (a, b *tensor.Tensor) { return slotReuseInputs(t) }
	serialOut := run(t, DefaultSessionConfig(), makeInputs)
	defer serialOut.Close()
	assertF64Equal(t, "serial", readF64(t, serialOut), slotReuseWant)

	parallelCfg := DefaultSessionConfig()
	parallelCfg.Parallel = true
	parallelCfg.MaxWorkers = 4
	parallelOut := run(t, parallelCfg, makeInputs)
	defer parallelOut.Close()
	assertF64Equal(t, "parallel", readF64(t, parallelOut), slotReuseWant)
	assertF64Equal(t, "serial tak berubah setelah parallel", readF64(t, serialOut), slotReuseWant)
	if serialOut == parallelOut {
		t.Fatalf("output dua run berbagi tensor yang sama")
	}
}

// TestSlotReuseRunCPUParity membuktikan jalur RunCPU (yang menghitung dan
// melampirkan MemoryPlan sendiri) juga memakai reuse tanpa mengubah hasil.
func TestSlotReuseRunCPUParity(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	a, b := slotReuseInputs(t)
	defer a.Close()
	defer b.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{aID: a, bID: b})
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	out := outs[outID]
	if out == nil {
		t.Fatalf("output %d hilang dari RunCPU", outID)
	}
	defer out.Close()
	assertF64Equal(t, "RunCPU", readF64(t, out), slotReuseWant)
	assertF64Equal(t, "input a tak tertimpa", readF64(t, a), []float64{1, 2, 3, 4})
}
