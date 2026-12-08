package workflow

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// buildChainWorkflow membuat rantai a -> b -> tool c -> resp dengan
// penghitung panggilan per node untuk membuktikan node yang sudah selesai
// tidak dijalankan ulang saat resume.
func buildChainWorkflow(calls map[string]int) *Definition {
	mk := func(id, val string) NodeFunc {
		return TransformFunc(func(in NodeInput) (any, error) {
			calls[id]++
			return val, nil
		})
	}
	a := testNode("a", NodeTransform, nil, mk("a", "A"))
	a.OutputType = "string"
	b := testNode("b", NodeTransform, []string{"a"}, mk("b", "B"))
	b.InputType = "string"
	b.OutputType = "string"
	c := testNode("c", NodeTool, []string{"b"}, mk("c", "C"))
	c.InputType = "string"
	c.OutputType = "string"
	c.IdempotencyKey = "charge"
	resp := testNode("resp", NodeResponse, []string{"c"}, ResponseHandler)
	resp.InputType = "string"
	return &Definition{Name: "chain", Version: "1", Nodes: []Node{a, b, c, resp}}
}

func TestEnginePauseResumeDoesNotRepeatCompletedNodes(t *testing.T) {
	calls := map[string]int{}
	def := buildChainWorkflow(calls)
	store := NewMemoryCheckpointStore(0)
	registry := NewEffectRegistry()

	run, state, err := NewEngine().Start(context.Background(), def, "input", RunOptions{
		TenantID:        "tenant-a",
		PauseAfterSteps: 2,
		CheckpointStore: store,
		Effects:         registry,
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if run.Status != RunPaused {
		t.Fatalf("status=%s want paused", run.Status)
	}
	if state == nil || state.Status != RunPaused || state.StepsExecuted != 2 {
		t.Fatalf("state=%+v want paused/2 steps", state)
	}
	if len(state.Records) != 2 || calls["c"] != 0 {
		t.Fatalf("records=%d calls=%v want 2 records, c belum jalan", len(state.Records), calls)
	}

	// Checkpoint tersimpan di store per tenant dan dapat dimuat ulang.
	cp, err := store.Load(context.Background(), "tenant-a", run.ID)
	if err != nil {
		t.Fatalf("store Load: %v", err)
	}
	data, err := cp.State.MarshalCheckpoint()
	if err != nil {
		t.Fatal(err)
	}
	loadedState, err := UnmarshalCheckpoint(data)
	if err != nil {
		t.Fatalf("UnmarshalCheckpoint: %v", err)
	}

	// Resume dengan engine baru dan registry baru (restored dari state).
	run2, finalState, err := NewEngine().Resume(context.Background(), def, "input-again", loadedState, RunOptions{
		TenantID:        "tenant-a",
		CheckpointStore: store,
		Effects:         NewEffectRegistry(),
	})
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if run2.Status != RunCompleted || run2.Result != "C" {
		t.Fatalf("run2 status=%s result=%v want completed/C", run2.Status, run2.Result)
	}
	if calls["a"] != 1 || calls["b"] != 1 || calls["c"] != 1 {
		t.Fatalf("calls=%v want masing-masing 1 (tidak ada pengulangan)", calls)
	}
	if finalState == nil || len(finalState.CommittedEffects) != 1 {
		t.Fatalf("committed effects=%+v want 1", finalState)
	}
	if finalState.CommittedEffects[0].Key != "charge|c|0" {
		t.Fatalf("effect key=%q want charge|c|0", finalState.CommittedEffects[0].Key)
	}

	// Checkpoint selesai dihapus dari store oleh engine.
	if _, err := store.Load(context.Background(), "tenant-a", run.ID); !errors.Is(err, ErrCheckpointNotFound) {
		t.Fatalf("Load setelah complete err=%v want ErrCheckpointNotFound", err)
	}
	// State completed tidak dapat di-resume lagi.
	if _, _, err := NewEngine().Resume(context.Background(), def, "x", finalState, RunOptions{}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Resume completed err=%v want ErrInvalidState", err)
	}
}

func TestEngineResumeTenantIsolationAndTamper(t *testing.T) {
	calls := map[string]int{}
	def := buildChainWorkflow(calls)
	store := NewMemoryCheckpointStore(0)
	_, state, err := NewEngine().Start(context.Background(), def, "input", RunOptions{
		TenantID: "tenant-a", PauseAfterSteps: 2, CheckpointStore: store,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Load(context.Background(), "tenant-b", state.RunID); !errors.Is(err, ErrCheckpointNotFound) {
		t.Fatalf("Load tenant salah err=%v want ErrCheckpointNotFound", err)
	}
	if _, _, err := NewEngine().Resume(context.Background(), def, "input", state, RunOptions{TenantID: "tenant-b"}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Resume tenant salah err=%v want ErrInvalidState", err)
	}
	if calls["c"] != 0 {
		t.Fatalf("calls c=%d want 0 (resume ditolak sebelum eksekusi)", calls["c"])
	}

	data, err := state.MarshalCheckpoint()
	if err != nil {
		t.Fatal(err)
	}
	tampered := []byte(strings.Replace(string(data), "tenant-a", "tenant-b", 1))
	if _, err := UnmarshalCheckpoint(tampered); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("tampered checkpoint err=%v want digest ErrInvalidState", err)
	}
	if _, err := UnmarshalCheckpoint([]byte(`{"schema_version":99,"digest":"x","state":{}}`)); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("versi masa depan err=%v want ErrUnsupportedSerializationVersion", err)
	}
}

func TestRunStateTransitionsAndRedaction(t *testing.T) {
	state := &RunState{
		SchemaVersion: CheckpointSchemaVersion, RunID: "run-1",
		DefinitionName: "chain", DefinitionVersion: "1", Status: RunPending,
	}
	if err := state.Transition(RunCompleted); err == nil {
		t.Fatal("pending -> completed harus ditolak")
	}
	if err := state.Transition(RunRunning); err != nil {
		t.Fatal(err)
	}
	if err := state.Transition(RunPaused); err != nil {
		t.Fatal(err)
	}
	if err := state.Transition(RunRunning); err != nil {
		t.Fatal(err)
	}
	if err := state.Transition(RunCompleted); err != nil {
		t.Fatal(err)
	}
	if err := state.Transition(RunRunning); err == nil {
		t.Fatal("completed -> running harus ditolak (terminal)")
	}

	paused := &RunState{
		SchemaVersion: CheckpointSchemaVersion, RunID: "run-2", TenantID: "t1",
		DefinitionName: "chain", DefinitionVersion: "1", Status: RunPaused,
		Records: map[string]NodeRecord{
			"a": {Status: NodeRecordCompleted, Output: []byte(`"A"`), Step: 1, Iterations: 1},
		},
		CommittedEffects: []EffectRecord{{Key: "charge|c|0", NodeID: "c"}},
	}
	redacted := paused.Redacted()
	if !redacted.OutputsRedacted || redacted.Records["a"].Output != nil || redacted.CommittedEffects[0].Key != "" {
		t.Fatalf("redacted=%+v want outputs dan effect keys dibersihkan", redacted)
	}
	calls := map[string]int{}
	def := buildChainWorkflow(calls)
	if _, _, err := NewEngine().Resume(context.Background(), def, "x", redacted, RunOptions{}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Resume redacted err=%v want ErrInvalidState", err)
	}
}

func TestEffectRegistryDoCommitsOnce(t *testing.T) {
	registry := NewEffectRegistry()
	calls := 0
	work := func() error { calls++; return nil }
	executed, err := registry.Do(context.Background(), "op-1", work)
	if err != nil || !executed || calls != 1 {
		t.Fatalf("Do pertama executed=%v err=%v calls=%d", executed, err, calls)
	}
	executed, err = registry.Do(context.Background(), "op-1", work)
	if err != nil || executed || calls != 1 {
		t.Fatalf("Do kedua executed=%v err=%v calls=%d want false/nil/1", executed, err, calls)
	}

	boom := errors.New("boom")
	if _, err := registry.Do(context.Background(), "op-2", func() error { return boom }); !errors.Is(err, boom) {
		t.Fatalf("Do gagal err=%v want boom", err)
	}
	if registry.Has("op-2") {
		t.Fatal("op yang gagal tidak boleh ter-commit")
	}
	restored := NewEffectRegistry()
	restored.Restore([]EffectRecord{{Key: "op-1", NodeID: "c"}})
	if !restored.Has("op-1") {
		t.Fatal("Restore tidak menandai op-1")
	}
}

func TestEngineResumeBudgetIsCumulative(t *testing.T) {
	calls := map[string]int{}
	def := buildChainWorkflow(calls)
	_, state, err := NewEngine().Start(context.Background(), def, "input", RunOptions{PauseAfterSteps: 2})
	if err != nil {
		t.Fatal(err)
	}
	// Total budget 2 sudah terpakai 2 step sebelum pause; resume tidak boleh
	// menjalankan step ketiga.
	run, _, err := NewEngine().Resume(context.Background(), def, "input", state, RunOptions{Budget: Budget{MaxSteps: 2}})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Resume err=%v want ErrResourceExhausted", err)
	}
	if run.StepsExecuted != 2 || calls["c"] != 0 {
		t.Fatalf("steps=%d calls=%v want 2 dan c belum jalan", run.StepsExecuted, calls)
	}
}
