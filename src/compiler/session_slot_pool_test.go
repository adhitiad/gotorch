package compiler

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func startSlotPoolSession(t *testing.T, cfg SessionConfig) *Session {
	t.Helper()
	session := NewSession(cfg)
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("session.Start: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	return session
}

func compileSlotReuseGraph(t *testing.T, session *Session, g *Graph) *CompiledGraph {
	t.Helper()
	compiled, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("session.Compile: %v", err)
	}
	if compiled.Memory == nil {
		t.Fatalf("compiled graph missing MemoryPlan")
	}
	return compiled
}

func runSlotReuseSession(t *testing.T, session *Session, compiled *CompiledGraph, aID, bID, outID ValueID) *tensor.Tensor {
	t.Helper()
	a, b := slotReuseInputs(t)
	defer a.Close()
	defer b.Close()
	outs, _, err := session.Run(context.Background(), compiled, map[ValueID]any{aID: a, bID: b})
	if err != nil {
		t.Fatalf("session.Run: %v", err)
	}
	out := outs[outID]
	if out == nil {
		t.Fatalf("output %d missing", outID)
	}
	assertF64Equal(t, "session output", readF64(t, out), slotReuseWant)
	assertF64Equal(t, "input a tak tertimpa", readF64(t, a), []float64{1, 2, 3, 4})
	return out
}

// TestSessionSlotPoolAmortizesTemplates membuktikan template slot dibuat
// sekali per kunci (dtype, kapasitas, slot) dan dipakai ulang antar-run
// sesi: statistik pool tidak tumbuh setelah run pertama.
func TestSessionSlotPoolAmortizesTemplates(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	session := startSlotPoolSession(t, DefaultSessionConfig())
	compiled := compileSlotReuseGraph(t, session, g)
	pool := session.slotPool
	if pool == nil {
		t.Fatalf("session pool nil after Start")
	}

	first := runSlotReuseSession(t, session, compiled, aID, bID, outID)
	defer first.Close()
	templates, totalBytes, closed := pool.stats()
	if closed || templates != 2 || totalBytes != 64 {
		t.Fatalf("after run1 pool stats=(%d templates, %d bytes, closed=%v), want (2, 64, false)", templates, totalBytes, closed)
	}
	firstVals := readF64(t, first)

	second := runSlotReuseSession(t, session, compiled, aID, bID, outID)
	defer second.Close()
	if second == first {
		t.Fatalf("runs share output tensor")
	}
	templates, totalBytes, _ = pool.stats()
	if templates != 2 || totalBytes != 64 {
		t.Fatalf("after run2 pool stats=(%d, %d), want (2, 64): templates must amortize", templates, totalBytes)
	}
	assertF64Equal(t, "run1 output unchanged after run2", readF64(t, first), firstVals)
}

// TestSessionSlotPoolConcurrentRuns membuktikan Run konkuren satu sesi
// dengan pool bersama menghasilkan output yang benar (lease template
// per-executor mencegah dua run berbagi storage yang sama).
func TestSessionSlotPoolConcurrentRuns(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	session := startSlotPoolSession(t, DefaultSessionConfig())
	compiled := compileSlotReuseGraph(t, session, g)

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			a, err := tensor.From([]float64{1, 2, 3, 4}, 4)
			if err != nil {
				errs <- err
				return
			}
			defer a.Close()
			b, err := tensor.From([]float64{10, 50, 30, 40}, 4)
			if err != nil {
				errs <- err
				return
			}
			defer b.Close()
			outs, _, err := session.Run(context.Background(), compiled, map[ValueID]any{aID: a, bID: b})
			if err != nil {
				errs <- fmt.Errorf("worker %d run: %w", w, err)
				return
			}
			out := outs[outID]
			if out == nil {
				errs <- fmt.Errorf("worker %d: output missing", w)
				return
			}
			defer out.Close()
			got, err := tensor.Read[float64](out)
			if err != nil {
				errs <- err
				return
			}
			for i := range slotReuseWant {
				if got[i] != slotReuseWant[i] {
					errs <- fmt.Errorf("worker %d: out[%d]=%v want %v", w, i, got[i], slotReuseWant[i])
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

// TestSessionSlotPoolBudgetAndDisabled membuktikan budget kecil menolak
// retensi template (lease jatuh ke alokasi segar, hasil tetap benar) dan
// konfigurasi negatif menonaktifkan pool bersama sepenuhnya.
func TestSessionSlotPoolBudgetAndDisabled(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)

	budgetCfg := DefaultSessionConfig()
	budgetCfg.SlotPoolMaxBytes = 1
	budgetSession := startSlotPoolSession(t, budgetCfg)
	compiled := compileSlotReuseGraph(t, budgetSession, g)
	out := runSlotReuseSession(t, budgetSession, compiled, aID, bID, outID)
	_ = out.Close()
	if templates, _, _ := budgetSession.slotPool.stats(); templates != 0 {
		t.Fatalf("budget=1 pool templates=%d, want 0 (nothing retained)", templates)
	}

	disabledCfg := DefaultSessionConfig()
	disabledCfg.SlotPoolMaxBytes = -1
	disabledSession := startSlotPoolSession(t, disabledCfg)
	if disabledSession.slotPool != nil {
		t.Fatalf("SlotPoolMaxBytes=-1 must disable the session pool")
	}
	compiledDisabled := compileSlotReuseGraph(t, disabledSession, g)
	outDisabled := runSlotReuseSession(t, disabledSession, compiledDisabled, aID, bID, outID)
	_ = outDisabled.Close()
}

// buildSlotReuseGraphDims adalah varian rantai uji dengan bentuk lain
// (byte per slot sama) untuk bukti berbagi template lintas-graph.
func buildSlotReuseGraphDims(t *testing.T, dims []int64) (g *Graph, aID, bID, outID ValueID) {
	t.Helper()
	g = NewGraph("slot-reuse-dims")
	mkVal := func() *Value {
		v, err := g.AddValue(dtype.Float64, dims)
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
	return g, a.ID, b.ID, out.Outputs[0].ID
}

// TestSessionSlotPoolSharedAcrossGraphs membuktikan dua graph berbeda
// dengan kapasitas slot sama berbagi satu template pool.
func TestSessionSlotPoolSharedAcrossGraphs(t *testing.T) {
	session := startSlotPoolSession(t, DefaultSessionConfig())
	pool := session.slotPool

	g1, a1, b1, _, _, _, _, out1 := buildSlotReuseGraph(t)
	compiled1 := compileSlotReuseGraph(t, session, g1)
	out := runSlotReuseSession(t, session, compiled1, a1, b1, out1)
	_ = out.Close()

	g2, a2, b2, out2 := buildSlotReuseGraphDims(t, []int64{2, 2})
	compiled2 := compileSlotReuseGraph(t, session, g2)
	{
		a2Tensor, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer a2Tensor.Close()
		b2Tensor, err := tensor.From([]float64{10, 50, 30, 40}, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer b2Tensor.Close()
		outs, _, err := session.Run(context.Background(), compiled2, map[ValueID]any{a2: a2Tensor, b2: b2Tensor})
		if err != nil {
			t.Fatalf("session.Run graph2: %v", err)
		}
		out2Tensor := outs[out2]
		if out2Tensor == nil {
			t.Fatalf("graph2 output missing")
		}
		defer out2Tensor.Close()
		assertF64Equal(t, "graph2 output", readF64(t, out2Tensor), slotReuseWant)
	}

	if templates, totalBytes, _ := pool.stats(); templates != 2 || totalBytes != 64 {
		t.Fatalf("cross-graph pool stats=(%d, %d), want (2, 64): same-size slots shared across graphs", templates, totalBytes)
	}
}

// TestSlotPoolSameKeyOverlappingSlotsDoNotAlias adalah regresi untuk
// berbagi template lintas-slot: v1 dan w1 berukuran sama (kunci pool
// (dtype,bytes) identik) dan live-range keduanya tumpang tindih sampai
// dikonsumsi bersama oleh v2. Template w1 tidak boleh menimpa storage
// v1 yang masih hidup — pada bug lama output dan handle v1 membaca data
// w1. Kunci per-slot mencegahnya; handle v1/w1 tetap utuh pasca-run
// karena tidak ada pemegang slot sekuensial berikutnya pada graph ini.
func TestSlotPoolSameKeyOverlappingSlotsDoNotAlias(t *testing.T) {
	g := NewGraph("slot-pool-overlap")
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
	aV, bV := mkVal(), mkVal()
	v1 := mkNode(OpAdd, aV, bV).Outputs[0]
	w1 := mkNode(OpMul, aV, bV).Outputs[0]
	v2 := mkNode(OpMul, v1, w1).Outputs[0]
	outNode := mkNode(OpOutput, v2)
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	aID, bID, outID := aV.ID, bV.ID, outNode.Outputs[0].ID

	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	memPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	if memPlan.AllocatorID(v1.ID) == memPlan.AllocatorID(w1.ID) {
		t.Fatalf("prasyarat tes: v1/w1 harus slot berbeda (live-range tumpang tindih)")
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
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
		t.Fatalf("output bukan *tensor.Tensor")
	}
	// v1=[11,52,33,44], w1=[10,100,90,160], out=v1*w1=[110,5200,2970,7040].
	assertF64Equal(t, "output", readF64(t, out), []float64{110, 5200, 2970, 7040})

	v1Handle, ok := engine.Outputs()[v1.ID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("intermediate v1 bukan *tensor.Tensor")
	}
	assertF64Equal(t, "v1 utuh", readF64(t, v1Handle), []float64{11, 52, 33, 44})
	w1Handle, ok := engine.Outputs()[w1.ID].(*tensor.Tensor)
	if !ok {
		t.Fatalf("intermediate w1 bukan *tensor.Tensor")
	}
	assertF64Equal(t, "w1 utuh", readF64(t, w1Handle), []float64{10, 100, 90, 160})
}

// TestSessionSlotPoolClosedOnStop membuktikan Stop menutup pool sesi
// setelah operasi aktif terkuras dan melepas referensinya.
func TestSessionSlotPoolClosedOnStop(t *testing.T) {
	g, aID, bID, _, _, _, _, outID := buildSlotReuseGraph(t)
	session := NewSession(DefaultSessionConfig())
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("session.Start: %v", err)
	}
	compiled := compileSlotReuseGraph(t, session, g)
	out := runSlotReuseSession(t, session, compiled, aID, bID, outID)
	_ = out.Close()
	pool := session.slotPool
	if pool == nil {
		t.Fatalf("pool nil before Stop")
	}
	if err := session.Close(); err != nil {
		t.Fatalf("session.Close: %v", err)
	}
	if session.slotPool != nil {
		t.Fatalf("session.slotPool must be released on Stop")
	}
	if templates, _, closed := pool.stats(); !closed || templates != 0 {
		t.Fatalf("pool after Stop: templates=%d closed=%v, want (0, true)", templates, closed)
	}
}

// TestSlotTemplatePoolReplacesInvalidEntry memin akun budget pool: entri
// dengan template yang sudah tidak valid diganti tanpa menggandakan
// totalBytes.
func TestSlotTemplatePoolReplacesInvalidEntry(t *testing.T) {
	pool := newSlotTemplatePool(0)
	t.Cleanup(pool.close)
	key := slotTemplateKey{dtype: dtype.Float64, capacityBytes: 32, slot: 3}
	token := slotLeaseToken{slot: 3, value: 7, valid: true}

	first, ok := pool.acquire(key, token)
	if !ok {
		t.Fatalf("acquire pertama ditolak")
	}
	if err := first.Close(); err != nil {
		t.Fatalf("close template: %v", err)
	}
	second, ok := pool.acquire(key, token)
	if !ok {
		t.Fatalf("acquire pengganti ditolak")
	}
	if second == first {
		t.Fatalf("template invalid tidak diganti")
	}
	templates, totalBytes, _ := pool.stats()
	if templates != 1 || totalBytes != 32 {
		t.Fatalf("stats=(%d, %d), want (1, 32) tanpa hitung ganda", templates, totalBytes)
	}
}
