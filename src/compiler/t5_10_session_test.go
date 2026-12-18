package compiler

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/runtime"
	"github.com/adhitiad/gotorch/src/tensor"
)

// t510Recorder adalah komponen runtime pembanding urutan lifecycle.
type t510Recorder struct {
	name string
	log  *[]string
}

func (c t510Recorder) Name() string { return c.name }
func (c t510Recorder) Start(context.Context) error {
	*c.log = append(*c.log, "start:"+c.name)
	return nil
}
func (c t510Recorder) Stop(context.Context) error {
	*c.log = append(*c.log, "stop:"+c.name)
	return nil
}

func t510Run(t *testing.T, s *Session, compiled *CompiledGraph, xID, yID ValueID, x, y float32) (*tensor.Tensor, ExecutionMetrics) {
	t.Helper()
	tx := tensorFloat32(t, x, x)
	defer tx.Close()
	ty := tensorFloat32(t, y, y)
	defer ty.Close()
	outs, metrics, err := s.Run(context.Background(), compiled, map[ValueID]any{xID: tx, yID: ty})
	if err != nil {
		t.Fatalf("Session.Run: %v", err)
	}
	var outID ValueID
	for _, step := range compiled.Plan.Steps() {
		if step.Op == OpOutput {
			outID = step.Outputs[0]
		}
	}
	tt, ok := outs[outID]
	if !ok {
		t.Fatal("session run missing output tensor")
	}
	vals, err := tensor.Read[float32](tt)
	if err != nil {
		t.Fatal(err)
	}
	cp := tensorFloat32(t, vals...)
	return cp, metrics
}

// TestSessionRuntimeManagerLifecycle membuktikan item 1: sesi compiler
// dipasang sebagai komponen runtime.Manager; compile/execute berjalan
// saat manager running dan berhenti bekerja setelah manager ditutup.
func TestSessionRuntimeManagerLifecycle(t *testing.T) {
	var _ runtime.Component = (*Session)(nil)

	g, x, y := buildT59AddMulGraph(t, false)
	var log []string
	session := NewSession(SessionConfig{Name: "compiler-session", WarmupRuns: 1})
	manager, err := runtime.NewManager(t510Recorder{name: "before", log: &log}, session, t510Recorder{name: "after", log: &log})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	ctx := context.Background()
	if err := manager.Start(ctx); err != nil {
		t.Fatalf("Manager.Start: %v", err)
	}
	if session.State() != "running" {
		t.Fatalf("session state = %s, want running", session.State())
	}

	compiled, err := session.Compile(ctx, g)
	if err != nil {
		t.Fatalf("Session.Compile: %v", err)
	}
	if compiled.Plan == nil || compiled.Memory == nil {
		t.Fatal("compiled artifact incomplete")
	}
	if compiled.CompileDuration < 0 {
		t.Fatalf("negative compile duration %v", compiled.CompileDuration)
	}

	var metrics ExecutionMetrics
	for i := 0; i < 3; i++ {
		got, m := t510Run(t, session, compiled, x.ID, y.ID, 2, 3)
		want := tensorFloat32(t, 15, 15)
		assertTensorClose(t, got, want, 1e-5)
		_ = want.Close()
		_ = got.Close()
		metrics = m
	}
	if metrics.Dispatches < 3 {
		t.Fatalf("dispatches = %d, want >= 3 (add, mul, output)", metrics.Dispatches)
	}
	// Catatan: jam monotonik pada sebagian sandbox/CI sangat kasar (dapat
	// selalu nol untuk workload mikro), jadi yang diasertakan adalah
	// konsistensi struktural, bukan positivitas durasi terukur.
	if metrics.KernelTime < 0 || metrics.SyncTime < 0 || metrics.KernelTime > metrics.TotalTime {
		t.Fatalf("implausible metrics timing: total=%v kernel=%v sync=%v", metrics.TotalTime, metrics.KernelTime, metrics.SyncTime)
	}
	if metrics.AllocationBytes <= 0 {
		t.Fatalf("allocation bytes = %d, want positive output bytes", metrics.AllocationBytes)
	}
	if metrics.TransferBytes != 0 {
		t.Fatalf("transfer bytes = %d, want 0 on CPU-only path", metrics.TransferBytes)
	}
	if len(metrics.Queues) == 0 {
		t.Fatal("queue breakdown empty")
	}

	profile := session.Profile()
	if profile.PlansCompiled != 1 || profile.Runs != 3 {
		t.Fatalf("profile counts: %+v", profile)
	}
	// Fase-fase dicatat terpisah (compile vs cold/warmup/steady). Positivitas
	// durasi tidak diasertakan: jam monotonik dapat nol untuk workload mikro
	// pada sebagian lingkungan; konsistensi antarfield tetap wajib.
	if profile.CompileTotal != profile.CompileLast {
		t.Fatalf("single compile: total=%v last=%v must match", profile.CompileTotal, profile.CompileLast)
	}
	if profile.LastRun.Dispatches != metrics.Dispatches {
		t.Fatalf("profile last-run dispatches mismatch: %+v vs %+v", profile.LastRun, metrics)
	}

	if err := manager.Close(ctx); err != nil {
		t.Fatalf("Manager.Close: %v", err)
	}
	wantLog := []string{"start:before", "start:after", "stop:after", "stop:before"}
	if strings.Join(log, ",") != strings.Join(wantLog, ",") {
		t.Fatalf("lifecycle log = %v, want %v", log, wantLog)
	}
	if session.State() != "closed" {
		t.Fatalf("session state after manager close = %s", session.State())
	}
	if _, err := session.Compile(ctx, g); err == nil {
		t.Fatal("Compile after close must fail")
	}
	tx := tensorFloat32(t, 2, 2)
	defer tx.Close()
	if _, _, err := session.Run(ctx, compiled, map[ValueID]any{x.ID: tx}); err == nil {
		t.Fatal("Run after close must fail")
	}
	if err := session.Stop(ctx); err != nil {
		t.Fatalf("double Stop must be idempotent: %v", err)
	}
}

// TestSessionRequiresStartAndHonorsCancellation membuktikan lifecycle
// strict-start dan item 1 (cancel): sebelum Start compile gagal; konteks
// ter-cancel membatalkan run tanpa output dan tercatat sebagai run gagal.
func TestSessionRequiresStartAndHonorsCancellation(t *testing.T) {
	g, x, y := buildT59AddMulGraph(t, false)
	session := NewSession(SessionConfig{})
	if _, err := session.Compile(context.Background(), g); err == nil {
		t.Fatal("Compile before Start must fail")
	}
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()

	compiled, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	tx := tensorFloat32(t, 2, 2)
	defer tx.Close()
	ty := tensorFloat32(t, 3, 3)
	defer ty.Close()
	outs, _, err := session.Run(ctx, compiled, map[ValueID]any{x.ID: tx, y.ID: ty})
	if err == nil {
		t.Fatal("cancelled Run must fail")
	}
	if outs != nil {
		t.Fatal("cancelled Run must not expose outputs")
	}
	if session.Profile().FailedRuns < 1 {
		t.Fatalf("failed runs not recorded: %+v", session.Profile())
	}
}

// TestSessionConcurrentRuns membuktikan eksekusi konkuren berbagi sesi dan
// plan dengan aman (mode paralel), termasuk race-safety struktur sesi.
func TestSessionConcurrentRuns(t *testing.T) {
	g, x, y := buildT59AddMulGraph(t, false)
	session := NewSession(SessionConfig{Parallel: true, MaxWorkers: 2})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()
	compiled, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	want := tensorFloat32(t, 15, 15)
	defer want.Close()

	var wg sync.WaitGroup
	results := make([]*tensor.Tensor, 4)
	errs := make([]error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			got, _, err := func() (*tensor.Tensor, ExecutionMetrics, error) {
				tx := tensorFloat32(t, 2, 2)
				defer tx.Close()
				ty := tensorFloat32(t, 3, 3)
				defer ty.Close()
				outs, m, err := session.Run(context.Background(), compiled, map[ValueID]any{x.ID: tx, y.ID: ty})
				if err != nil {
					return nil, m, err
				}
				var outID ValueID
				for _, step := range compiled.Plan.Steps() {
					if step.Op == OpOutput {
						outID = step.Outputs[0]
					}
				}
				tt, ok := outs[outID]
				if !ok {
					return nil, m, errSessionTestNoOutput
				}
				vals, err := tensor.Read[float32](tt)
				if err != nil {
					return nil, m, err
				}
				return tensorFloat32(t, vals...), m, nil
			}()
			results[slot] = got
			errs[slot] = err
		}(i)
	}
	wg.Wait()
	for i := range errs {
		if errs[i] != nil {
			t.Fatalf("concurrent run %d: %v", i, errs[i])
		}
		assertTensorClose(t, results[i], want, 1e-5)
		_ = results[i].Close()
	}
	if session.Profile().Runs != 4 {
		t.Fatalf("profile runs = %d, want 4: %+v", session.Profile().Runs, session.Profile())
	}
}

var errSessionTestNoOutput = errors.New("no tensor output")

// TestSessionDiagnosticsExcludeTensorData membuktikan item 6/7: JSON profil
// dan explain-plan machine-readable tetapi tidak membocorkan nilai input
// atau konstanta (sentinel 987654.321).
func TestSessionDiagnosticsExcludeTensorData(t *testing.T) {
	g := buildT59ConstantGraph(t, 987654.321)
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()
	compiled, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	// Jalankan dengan input sentinel juga.
	var xID ValueID
	for _, v := range g.Values() {
		if _, isConst := g.GetConstantValue(v.ID); !isConst && v.From == nil {
			xID = v.ID
		}
	}
	tx := tensorFloat32(t, 987654.321, 987654.321)
	defer tx.Close()
	if _, _, err := session.Run(context.Background(), compiled, map[ValueID]any{xID: tx}); err != nil {
		t.Fatalf("Run: %v", err)
	}

	profileJSON, err := session.ProfileJSON()
	if err != nil {
		t.Fatalf("ProfileJSON: %v", err)
	}
	explainJSON, err := compiled.ExplainJSON()
	if err != nil {
		t.Fatalf("ExplainJSON: %v", err)
	}
	for name, data := range map[string][]byte{"profile": profileJSON, "explain": explainJSON} {
		if strings.Contains(string(data), "987654") {
			t.Fatalf("%s JSON leaked tensor/constant data: %s", name, data)
		}
	}
	var decoded map[string]any
	if err := json.Unmarshal(profileJSON, &decoded); err != nil {
		t.Fatalf("profile JSON not machine-readable: %v", err)
	}
	if decoded["state"] != "running" || decoded["plans_compiled"] == nil {
		t.Fatalf("unexpected profile JSON fields: %s", profileJSON)
	}
	if !strings.Contains(string(explainJSON), `"graph_id"`) || !strings.Contains(string(explainJSON), `"steps"`) {
		t.Fatalf("explain JSON missing expected fields: %s", explainJSON)
	}
}

// TestSessionCompiledCacheHit membuktikan Compile sesi memakai cache
// semantik dan mencatat hit pada kompilasi kedua.
func TestSessionCompiledCacheHit(t *testing.T) {
	g, _, _ := buildT59AddMulGraph(t, false)
	session := NewSession(SessionConfig{Cache: NewUnboundedCompileCache()})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()
	first, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("first Compile: %v", err)
	}
	if first.CacheHit {
		t.Fatal("first compile must be a miss")
	}
	second, err := session.Compile(context.Background(), g)
	if err != nil {
		t.Fatalf("second Compile: %v", err)
	}
	if !second.CacheHit {
		t.Fatal("second compile of same graph must hit session cache")
	}
	if session.Profile().CacheHits < 1 {
		t.Fatalf("cache hits not recorded: %+v", session.Profile())
	}
}

// TestSessionProfilePhasesWithoutRuns memastikan profil pada sesi baru
// berfase nol yang masuk akal (bukan nilai karangan).
func TestSessionProfilePhasesWithoutRuns(t *testing.T) {
	session := NewSession(SessionConfig{})
	profile := session.Profile()
	if profile.State != "new" || profile.Runs != 0 || profile.ColdStart != 0 || profile.SteadyState != 0 {
		t.Fatalf("fresh profile = %+v", profile)
	}
}
