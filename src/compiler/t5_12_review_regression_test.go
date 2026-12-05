package compiler

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSessionCacheAcrossShuffledGraphsRegression adalah regresi review:
// kompilasi kedua atas graf yang identik secara semantik tetapi berbeda
// assignment ID harus hit cache, menginferensi graf target, dan menyusun
// memory plan yang valid (sebelumnya gagal karena output graf target masih
// bertipe Invalid saat NewMemoryPlan membaca metadata graf).
func TestSessionCacheAcrossShuffledGraphsRegression(t *testing.T) {
	session := NewSession(SessionConfig{Cache: NewCompileCache(0)})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()

	g1, _, _ := buildT59AddMulGraph(t, false)
	first, err := session.Compile(context.Background(), g1)
	if err != nil {
		t.Fatalf("first Compile: %v", err)
	}
	if first.CacheHit {
		t.Fatal("first compile must miss")
	}
	if first.Memory == nil || first.Memory.PeakBytes() <= 0 {
		t.Fatalf("first memory plan invalid: %+v", first.Memory)
	}

	g2, x2, y2 := buildT59AddMulGraph(t, true)
	second, err := session.Compile(context.Background(), g2)
	if err != nil {
		t.Fatalf("second Compile across shuffled graph: %v", err)
	}
	if !second.CacheHit {
		t.Fatal("second compile of structurally equal graph must hit semantic cache")
	}
	for _, n := range g2.Nodes() {
		for _, out := range n.Outputs {
			if out.DType == dtype.Invalid {
				t.Fatalf("node %d output value %d still uninferred after cache hit", n.ID, out.ID)
			}
		}
	}
	if second.Memory == nil {
		t.Fatal("second compile produced no memory plan")
	}
	if second.Memory.PeakBytes() != first.Memory.PeakBytes() {
		t.Fatalf("peak mismatch across equal graphs: first=%d second=%d", first.Memory.PeakBytes(), second.Memory.PeakBytes())
	}

	got, _ := t510Run(t, session, second, x2.ID, y2.ID, 2, 3)
	defer got.Close()
	want := tensorFloat32(t, 15, 15)
	defer want.Close()
	assertTensorClose(t, got, want, 1e-5)
}

// TestPutForGraphRejectsUnremappablePlanRegression adalah regresi review:
// PutForGraph harus menolak plan yang urutan step-nya tidak sama dengan
// urutan node graf (remapping posisional tidak akan benar), dan plan yang
// mereferensikan value di luar kanonik graf.
func TestPutForGraphRejectsUnremappablePlanRegression(t *testing.T) {
	g, _, _ := buildT59AddMulGraph(t, false)
	plan := lowerT59Plan(t, g, 1)
	cache := NewCompileCache(0)

	steps := plan.Steps()
	for i, j := 0, len(steps)-1; i < j; i, j = i+1, j-1 {
		steps[i], steps[j] = steps[j], steps[i]
	}
	reordered := &ExecutionPlan{graphID: g.GraphID(), steps: steps, maxWorkers: 1}
	if _, _, err := cache.PutForGraph(g, reordered, CompileCacheOptions{}, nil); err == nil {
		t.Fatal("PutForGraph must reject reordered plan")
	}

	steps2 := plan.Steps()
	steps2[0].Inputs = append([]ValueID(nil), steps2[0].Inputs...)
	if len(steps2[0].Inputs) > 0 {
		steps2[0].Inputs[0] = 9999
	}
	badValue := &ExecutionPlan{graphID: g.GraphID(), steps: steps2, maxWorkers: 1}
	if _, _, err := cache.PutForGraph(g, badValue, CompileCacheOptions{}, nil); err == nil {
		t.Fatal("PutForGraph must reject plan with non-canonical input value")
	}

	// Plan sah dari LowerGraph tetap diterima.
	if _, stored, err := cache.PutForGraph(g, plan, CompileCacheOptions{}, nil); !stored || err != nil {
		t.Fatalf("valid plan must be stored: stored=%v err=%v", stored, err)
	}
}

// TestSessionStopDrainsInFlightRegression adalah regresi review: Stop
// tidak boleh menutup registry sesi saat Compile/Run yang sudah mulai
// masih berjalan; Stop menunggu operasi aktif selesai lebih dulu.
func TestSessionStopDrainsInFlightRegression(t *testing.T) {
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	session.active.Add(1)
	stopped := make(chan error, 1)
	go func() { stopped <- session.Stop(context.Background()) }()

	deadline := time.Now().Add(2 * time.Second)
	for session.State() != "closed" {
		select {
		case err := <-stopped:
			t.Fatalf("Stop returned (%v) while an operation was still in flight", err)
		default:
		}
		if time.Now().After(deadline) {
			t.Fatalf("session state never became closed during drain (state=%s)", session.State())
		}
		time.Sleep(time.Millisecond)
	}
	select {
	case err := <-stopped:
		t.Fatalf("Stop returned (%v) while an operation was still in flight", err)
	default:
	}
	session.active.Done()
	select {
	case err := <-stopped:
		if err != nil {
			t.Fatalf("Stop after drain: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Stop did not return after drain")
	}
}

// TestFusionLegalityLayoutRegression adalah regresi review: pemeriksaan
// layout fusion dulu selalu mengembalikan contiguous sehingga value
// berlayout strided lolos. Sekarang layout efektif value yang dipakai.
func TestFusionLegalityLayoutRegression(t *testing.T) {
	g := NewGraph("t512-fusion-layout")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatal(err)
	}
	rl, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, rl.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	add.Outputs[0].Layout = tensor.LayoutStrided
	report := CheckFusionLegality(g, add, rl)
	if report.Legal {
		t.Fatal("strided internal value must not be fusion-legal")
	}
	for _, check := range report.Checks {
		if check.Name == "layout" && check.Passed {
			t.Fatal("layout check passed for strided value")
		}
	}
}

// TestFusionLegalityNilOutputRegression adalah regresi review: node dengan
// output nil harus menghasilkan laporan ilegal, bukan panic.
func TestFusionLegalityNilOutputRegression(t *testing.T) {
	g := NewGraph("t512-fusion-nil")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatal(err)
	}
	rl, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	rl.Outputs[0] = nil
	report := CheckFusionLegality(g, add, rl)
	if report.Legal {
		t.Fatal("nil-output node must not be fusion-legal")
	}
}

// TestAutotunerRejectsNegativeDurationsRegression adalah regresi review:
// kandidat yang mengembalikan durasi negatif dari fungsi pengukuran
// didiskualifikasi, bukan menang dengan median negatif.
func TestAutotunerRejectsNegativeDurationsRegression(t *testing.T) {
	candidates := []TuningCandidate{
		{Name: "negative", Backend: compute.BackendReference, MaxWorkers: 1},
		{Name: "positive", Backend: compute.BackendReference, MaxWorkers: 1},
	}
	at := &Autotuner{Enabled: true, Warmup: 0, Repetitions: 3, Candidates: candidates}
	best, err := at.Tune(func(c TuningCandidate) (time.Duration, error) {
		if c.Name == "negative" {
			return -time.Second, nil
		}
		return time.Millisecond, nil
	})
	if err != nil {
		t.Fatalf("Tune: %v", err)
	}
	if best.Name != "positive" {
		t.Fatalf("negative-duration candidate won tuning: %+v", best)
	}
}

// TestTuningStoreBoundRegression adalah regresi review: TuningStore kini
// terbatas; eviksi FIFO deterministik berdasarkan urutan penyisipan, dan
// penyimpanan ulang sebuah kunci menyegarkan urutannya.
func TestTuningStoreBoundRegression(t *testing.T) {
	store := NewTuningStoreWithLimit(2)
	cand := TuningCandidate{Name: "c", Backend: compute.BackendReference, MaxWorkers: 1}
	put := func(key string) {
		store.Put(key, TuningResult{Candidate: cand, Median: time.Microsecond, Samples: 1})
	}
	put("k1")
	put("k2")
	put("k3")
	if store.Len() != 2 {
		t.Fatalf("Len = %d, want 2", store.Len())
	}
	if _, ok := store.Get("k1"); ok {
		t.Fatal("oldest entry k1 must be evicted")
	}
	put("k2") // refresh k2
	put("k4") // evicts k3 (now oldest)
	if _, ok := store.Get("k2"); !ok {
		t.Fatal("refreshed entry k2 must survive")
	}
	if _, ok := store.Get("k3"); ok {
		t.Fatal("k3 must be evicted after k2 refresh")
	}
	if _, ok := store.Get("k4"); !ok {
		t.Fatal("newest entry k4 must be present")
	}
}

// TestSessionProfileRunsBeyondSampleCapRegression adalah regresi review:
// Runs sekarang menghitung SEMUA run sukses, bukan hanya sampel yang
// tercatat (sampel fase tetap dibatasi 4096).
func TestSessionProfileRunsBeyondSampleCapRegression(t *testing.T) {
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()
	session.runDurations = make([]time.Duration, 4096)
	session.totalRuns = 4096

	g, x, y := buildT59AddMulGraph(t, false)
	compiled, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	got, _ := t510Run(t, session, compiled, x.ID, y.ID, 2, 3)
	defer got.Close()
	if profile := session.Profile(); profile.Runs != 4097 {
		t.Fatalf("Runs = %d, want 4097 (4096 seeded samples + 1 real run)", profile.Runs)
	}
}

// TestFusionLegalityBatchedMatMulRegression adalah regresi review:
// legalitas fusion matmul+relu sekarang menerima matmul batched yang
// broadcast-compatible (kernel fused mendukungnya), dan tetap menolak
// batch yang tidak kompatibel.
func TestFusionLegalityBatchedMatMulRegression(t *testing.T) {
	build := func(t *testing.T, bShape []int64, infer bool) (*Graph, *Node, *Node) {
		g := NewGraph("t512-fusion-batched")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 2, 2})
		b, _ := g.AddValue(dtype.Float32, bShape)
		mm, err := g.AddNode(OpMatMul, a, b)
		if err != nil {
			t.Fatal(err)
		}
		rl, err := g.AddNode(OpRelu, mm.Outputs[0])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, rl.Outputs[0]); err != nil {
			t.Fatal(err)
		}
		if infer {
			if err := AssignInferredOutputs(g); err != nil {
				t.Fatalf("AssignInferredOutputs: %v", err)
			}
		}
		return g, mm, rl
	}

	g, mm, rl := build(t, []int64{2, 2}, true)
	if report := CheckFusionLegality(g, mm, rl); !report.Legal {
		t.Fatalf("batched matmul+relu must be fusion-legal, checks: %v", report.FailedReasons())
	}
	clone, err := g.Clone()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := FuseGraph(g); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	fused := false
	for _, n := range g.Nodes() {
		if n.Op == OpType(FusedMatMulRelu) {
			fused = true
		}
	}
	if !fused {
		t.Fatal("FuseGraph did not produce fused_matmul_relu for batched matmul")
	}

	ta, err := tensor.From[float32]([]float32{1, 0, 0, 1, 1, 2, 3, 4}, 2, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32]([]float32{1, 1, 1, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tb.Close()
	var aID, bID ValueID
	for _, v := range g.Values() {
		if v.From == nil {
			if aID == 0 {
				aID = v.ID
			} else {
				bID = v.ID
			}
		}
	}
	inputs := map[ValueID]any{aID: ta, bID: tb}
	got, err := RunCPU(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunCPU fused batched: %v", err)
	}
	want, err := RunEager(context.Background(), clone, inputs)
	if err != nil {
		t.Fatalf("RunEager clone: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, got), firstOutputTensor(t, want), 1e-5)

	// Kasus negatif dibangun tanpa inferensi: inferensi sendiri sudah
	// menolak batch tak kompatibel, dan legalitas harus menolaknya juga
	// berdasarkan shape input yang diketahui.
	g2, mm2, rl2 := build(t, []int64{3, 2, 2}, false)
	if report := CheckFusionLegality(g2, mm2, rl2); report.Legal {
		t.Fatal("incompatible batch dimensions must not be fusion-legal")
	}
}

// failAfterFirstExecutor meneruskan panggilan pertama ke executor asli lalu
// gagal pada panggilan berikutnya, sambil menangkap tensor hasil pertama.
type failAfterFirstExecutor struct {
	next     *CPUExecutor
	calls    int
	captured *tensor.Tensor
}

func (e *failAfterFirstExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	e.calls++
	if e.calls == 2 {
		return errors.New("boom")
	}
	if err := e.next.Execute(ctx, step, inputs, outputs); err != nil {
		return err
	}
	if e.captured == nil {
		for _, v := range outputs {
			if tt, ok := v.(*tensor.Tensor); ok {
				e.captured = tt
			}
		}
	}
	return nil
}

// TestEngineClosesIntermediatesOnFailureRegression adalah regresi review:
// pada run yang gagal, tensor intermediate hasil produksi step kini
// ditutup engine (serial dan paralel), sedangkan tensor input milik
// pemanggil tidak disentuh.
func TestEngineClosesIntermediatesOnFailureRegression(t *testing.T) {
	run := func(t *testing.T, parallel bool) {
		g, x, y := buildT59AddMulGraph(t, false)
		workers := 1
		if parallel {
			workers = 2
		}
		plan := lowerT59Plan(t, g, workers)
		registry, err := compute.NewDefaultCPURegistry()
		if err != nil {
			t.Fatal(err)
		}
		defer registry.Close()
		cpuExec, err := NewCPUExecutor(plan, registry)
		if err != nil {
			t.Fatal(err)
		}
		wrapped := &failAfterFirstExecutor{next: cpuExec}
		engine := NewExecutionEngine(plan, wrapped)
		tx := tensorFloat32(t, 2, 2)
		defer tx.Close()
		ty := tensorFloat32(t, 3, 3)
		defer ty.Close()
		engine.SetInputValue(x.ID, tx)
		engine.SetInputValue(y.ID, ty)
		var runErr error
		if parallel {
			runErr = engine.RunParallel(context.Background(), nil)
		} else {
			runErr = engine.Run(context.Background(), nil)
		}
		if runErr == nil {
			t.Fatal("expected failure from wrapper executor")
		}
		if wrapped.captured == nil {
			t.Fatal("wrapper did not capture first-step tensor")
		}
		if _, err := tensor.Read[float32](wrapped.captured); err == nil {
			t.Fatal("intermediate tensor must be closed after failed run")
		}
		if _, err := tensor.Read[float32](tx); err != nil {
			t.Fatalf("caller input tensor must remain open: %v", err)
		}
		if _, err := tensor.Read[float32](ty); err != nil {
			t.Fatalf("caller input tensor must remain open: %v", err)
		}
	}
	t.Run("serial", func(t *testing.T) { run(t, false) })
	t.Run("parallel", func(t *testing.T) { run(t, true) })
}
