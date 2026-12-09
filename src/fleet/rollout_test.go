package fleet_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

type rolloutAuditCollector struct {
	mu     sync.Mutex
	events []fleet.RolloutAuditEvent
}

func (c *rolloutAuditCollector) sink(e fleet.RolloutAuditEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, e)
}

func (c *rolloutAuditCollector) has(action, outcome string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range c.events {
		if e.Action == action && e.Outcome == outcome {
			return true
		}
	}
	return false
}

func rolloutFixture(t *testing.T, policy fleet.RolloutPolicy) (*fleet.RolloutCoordinator, *fakeClock, *rolloutAuditCollector) {
	t.Helper()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	collector := &rolloutAuditCollector{}
	coordinator, err := fleet.NewRolloutCoordinator(policy, fleet.RolloutOptions{Now: clock.Now, AuditSink: collector.sink})
	if err != nil {
		t.Fatal(err)
	}
	return coordinator, clock, collector
}

func newRevision() fleet.Revision {
	return fleet.Revision{
		BinaryVersion:  "v1.3.0",
		ConfigRevision: "cfg-8",
		Models:         []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}},
	}
}

func rolloutInstance(id string, revision fleet.Revision, generation uint64, sessions, streaming int) fleet.RolloutInstance {
	return fleet.RolloutInstance{
		InstanceID: id, Revision: revision, Generation: generation,
		Lifecycle: fleet.LifecycleActive, Ready: true,
		ActiveSessions: sessions, Streaming: streaming,
	}
}

func actionKinds(actions []fleet.RolloutAction) []fleet.RolloutActionKind {
	kinds := make([]fleet.RolloutActionKind, len(actions))
	for i, a := range actions {
		kinds[i] = a.Kind
	}
	return kinds
}

func TestRolloutPolicyValidation(t *testing.T) {
	valid := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	if _, err := fleet.NewRolloutCoordinator(valid, fleet.RolloutOptions{}); err != nil {
		t.Fatal(err)
	}
	invalid := []fleet.RolloutPolicy{
		{MaxSurge: 0, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort},
		{MaxSurge: 1, DrainTimeout: 0, OnDrainTimeout: fleet.DrainTimeoutAbort},
		{MaxSurge: 1, DrainTimeout: time.Minute},
		{MaxSurge: 257, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort},
		{MaxSurge: 1, DrainTimeout: 2 * time.Hour, OnDrainTimeout: fleet.DrainTimeoutAbort},
	}
	for i, policy := range invalid {
		if _, err := fleet.NewRolloutCoordinator(policy, fleet.RolloutOptions{}); err == nil {
			t.Fatalf("policy invalid #%d lolos", i)
		}
	}
}

func TestRolloutSurgeSequenceNeverDrainsBelowFloor(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutFailRemaining}
	coordinator, _, audit := rolloutFixture(t, policy)
	oldRev, target := validRevision(), newRevision()
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 2); err != nil {
		t.Fatal(err)
	}

	w1 := rolloutInstance("worker-1", oldRev, 3, 3, 0)
	w2 := rolloutInstance("worker-2", oldRev, 3, 1, 0)
	w3 := rolloutInstance("worker-3", target, 5, 0, 0)
	w4 := rolloutInstance("worker-4", target, 5, 0, 0)

	// Langkah 1: tanpa unavailable, hanya surge yang boleh bergerak.
	actions, status, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w1, w2})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionCreateInstance || actions[0].Count != 1 {
		t.Fatalf("langkah 1 harus 1 create surge: %+v", actions)
	}
	if status.State != "running" {
		t.Fatalf("status langkah 1: %+v", status)
	}

	// Surge ready: kini tepat satu old boleh di-drain (floor 2 dari 3).
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w1, w2, w3})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionDrainInstance || actions[0].InstanceID != "worker-1" {
		t.Fatalf("langkah 2 harus drain worker-1: %+v", actions)
	}
	if !coordinator.Draining("cluster-a", "inference", "worker-1") {
		t.Fatal("worker-1 harus berstatus draining sesudah Step")
	}

	// Drain selesai: retire worker-1 dan create surge berikutnya.
	if _, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{}); err != nil {
		t.Fatal(err)
	}
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w1, w2, w3})
	if err != nil {
		t.Fatal(err)
	}
	kinds := actionKinds(actions)
	if len(kinds) != 2 || kinds[0] != fleet.RolloutActionRetireInstance || kinds[1] != fleet.RolloutActionCreateInstance {
		t.Fatalf("langkah 3 harus retire+create: %+v", actions)
	}

	// Executor mengeksekusi: w1 pensiun, w4 lahir. Drain w2 kini boleh.
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w2, w3, w4})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionDrainInstance || actions[0].InstanceID != "worker-2" {
		t.Fatalf("langkah 4 harus drain worker-2: %+v", actions)
	}
	if _, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-2", fleet.SessionLoad{}); err != nil {
		t.Fatal(err)
	}
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w2, w3, w4})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionRetireInstance {
		t.Fatalf("langkah 5 harus retire worker-2: %+v", actions)
	}

	// Konvergen: dua instance pada target.
	actions, status, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w3, w4})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 0 || status.State != "complete" || status.AtTarget != 2 {
		t.Fatalf("final harus complete tanpa aksi: %+v %+v", actions, status)
	}
	if stored, ok := coordinator.Status("cluster-a", "inference"); !ok || stored.State != "complete" {
		t.Fatalf("status tersimpan: %+v %v", stored, ok)
	}
	if !audit.has("fleet.rollout.complete", "ok") {
		t.Fatal("audit rollout complete tidak terekam")
	}
	_ = w2
}

func TestRolloutUnavailableWithoutSurge(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 0, MaxUnavailable: 1, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	oldRev, target := validRevision(), newRevision()
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 2); err != nil {
		t.Fatal(err)
	}
	w1 := rolloutInstance("worker-1", oldRev, 3, 0, 0)
	w2 := rolloutInstance("worker-2", oldRev, 3, 0, 0)
	w3 := rolloutInstance("worker-3", target, 5, 0, 0)
	w4 := rolloutInstance("worker-4", target, 5, 0, 0)

	// Floor = 1: tepat satu drain boleh dimulai.
	actions, _, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w1, w2})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionDrainInstance || actions[0].InstanceID != "worker-1" {
		t.Fatalf("langkah 1: %+v", actions)
	}
	// w1 drain langsung selesai (load nol saat Step) -> retire + create pengganti.
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w1, w2})
	if err != nil {
		t.Fatal(err)
	}
	kinds := actionKinds(actions)
	if len(kinds) != 2 || kinds[0] != fleet.RolloutActionRetireInstance || kinds[1] != fleet.RolloutActionCreateInstance || actions[1].Count != 1 {
		t.Fatalf("langkah 2 harus retire+create: %+v", actions)
	}
	// w3 lahir: drain w2 boleh (available 2, floor 1).
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w2, w3})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 || actions[0].Kind != fleet.RolloutActionDrainInstance || actions[0].InstanceID != "worker-2" {
		t.Fatalf("langkah 3: %+v", actions)
	}
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w2, w3})
	if err != nil {
		t.Fatal(err)
	}
	// Retire w2 membuka slot surge yang sama untuk create pengganti.
	kinds = actionKinds(actions)
	if len(kinds) != 2 || kinds[0] != fleet.RolloutActionRetireInstance || kinds[1] != fleet.RolloutActionCreateInstance {
		t.Fatalf("langkah 4 harus retire+create: %+v", actions)
	}
	actions, status, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{w3, w4})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 0 || status.State != "complete" {
		t.Fatalf("final: %+v %+v", actions, status)
	}
}

func TestRolloutStepBoundsAndErrors(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	oldRev, target := validRevision(), newRevision()

	if _, _, err := coordinator.Step(ctx, "cluster-a", "inference", nil); !errors.Is(err, fleet.ErrRolloutNotFound) {
		t.Fatalf("step tanpa start: err = %v", err)
	}
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 2); err != nil {
		t.Fatal(err)
	}
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 2); err != nil {
		t.Fatalf("start idempoten sama ditolak: %v", err)
	}
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", oldRev, 6, 2); !errors.Is(err, fleet.ErrRolloutAlreadyActive) {
		t.Fatalf("start target berbeda: err = %v", err)
	}

	// Blocked: surge sudah ada tetapi belum ready pada target.
	pendingSurge := rolloutInstance("worker-3", target, 5, 0, 0)
	pendingSurge.Ready = false
	actions, status, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{
		rolloutInstance("worker-1", oldRev, 3, 0, 0),
		rolloutInstance("worker-2", oldRev, 3, 0, 0),
		pendingSurge,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 0 || status.State != "blocked" {
		t.Fatalf("harus blocked tanpa aksi: %+v %+v", actions, status)
	}

	dup := []fleet.RolloutInstance{
		rolloutInstance("worker-1", oldRev, 3, 0, 0),
		rolloutInstance("worker-1", oldRev, 3, 0, 0),
	}
	if _, _, err := coordinator.Step(ctx, "cluster-a", "inference", dup); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("instance duplikat: err = %v", err)
	}

	// MaxUnavailable melebihi replicas ditolak saat Start.
	coordinator2, _, _ := rolloutFixture(t, fleet.RolloutPolicy{
		MaxSurge: 0, MaxUnavailable: 2, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort,
	})
	if _, err := coordinator2.Start(ctx, "cluster-a", "inference", target, 5, 1); err == nil {
		t.Fatal("max unavailable > replicas harus ditolak")
	}
}

func TestRolloutDrainsNotReadyOldInstanceAndSkipsRetired(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	oldRev, target := validRevision(), newRevision()
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 2); err != nil {
		t.Fatal(err)
	}

	// worker-2 lama tetapi tidak ready (tidak menerima pekerjaan):
	// men-drain-nya tidak mengorbankan availability, U=0 pun boleh.
	notReadyOld := rolloutInstance("worker-2", oldRev, 3, 0, 0)
	notReadyOld.Ready = false
	actions, _, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{
		rolloutInstance("worker-1", oldRev, 3, 0, 0),
		notReadyOld,
	})
	if err != nil {
		t.Fatal(err)
	}
	foundDrain := false
	for _, action := range actions {
		if action.Kind == fleet.RolloutActionDrainInstance && action.InstanceID == "worker-2" {
			foundDrain = true
		}
	}
	if !foundDrain {
		t.Fatalf("instance lama not-ready harus dapat di-drain tanpa biaya availability: %+v", actions)
	}

	// Instance yang sudah retired tidak boleh di-retire berulang.
	retired := rolloutInstance("worker-2", oldRev, 3, 0, 0)
	retired.Lifecycle = fleet.LifecycleRetired
	retired.Ready = false
	actions, _, err = coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{
		rolloutInstance("worker-1", oldRev, 3, 0, 0),
		retired,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, action := range actions {
		if action.Kind == fleet.RolloutActionRetireInstance && action.InstanceID == "worker-2" {
			t.Fatalf("instance retired tidak boleh di-retire ulang: %+v", actions)
		}
	}
}

func TestRolloutDrainsPendingOldInstance(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 0, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", newRevision(), 5, 2); err != nil {
		t.Fatal(err)
	}
	pendingOld := rolloutInstance("worker-2", validRevision(), 3, 0, 0)
	pendingOld.Lifecycle = fleet.LifecyclePending
	pendingOld.Ready = false
	actions, _, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{
		rolloutInstance("worker-1", validRevision(), 3, 0, 0),
		pendingOld,
	})
	if err != nil {
		t.Fatal(err)
	}
	foundDrain := false
	for _, action := range actions {
		if action.Kind == fleet.RolloutActionDrainInstance && action.InstanceID == "worker-2" {
			foundDrain = true
		}
	}
	if !foundDrain {
		t.Fatalf("instance pending lama (tidak menerima pekerjaan) harus dapat di-drain: %+v", actions)
	}
}

func TestRolloutCompleteFlagClearsOnDrift(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 1, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	target := newRevision()
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", target, 5, 1); err != nil {
		t.Fatal(err)
	}
	done := rolloutInstance("worker-1", target, 5, 0, 0)
	if _, status, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{done}); err != nil || status.State != "complete" {
		t.Fatalf("harus complete: %+v %v", status, err)
	}
	if stored, _ := coordinator.Status("cluster-a", "inference"); stored.State != "complete" {
		t.Fatalf("status tersimpan harus complete: %+v", stored)
	}
	// Instance drift kembali ke revisi lama: complete harus gugur.
	drifted := rolloutInstance("worker-1", validRevision(), 3, 0, 0)
	if _, status, err := coordinator.Step(ctx, "cluster-a", "inference", []fleet.RolloutInstance{drifted}); err != nil || status.State == "complete" {
		t.Fatalf("drift tidak boleh complete: %+v %v", status, err)
	}
	if stored, _ := coordinator.Status("cluster-a", "inference"); stored.State == "complete" {
		t.Fatalf("Status() masih mengklaim complete sesudah drift: %+v", stored)
	}
}

func TestRolloutStepDoesNotMutateInputSlice(t *testing.T) {
	ctx := context.Background()
	policy := fleet.RolloutPolicy{MaxSurge: 1, MaxUnavailable: 1, DrainTimeout: time.Minute, OnDrainTimeout: fleet.DrainTimeoutAbort}
	coordinator, _, _ := rolloutFixture(t, policy)
	if _, err := coordinator.Start(ctx, "cluster-a", "inference", newRevision(), 5, 2); err != nil {
		t.Fatal(err)
	}
	input := []fleet.RolloutInstance{
		rolloutInstance("worker-2", validRevision(), 3, 0, 0),
		rolloutInstance("worker-1", validRevision(), 3, 0, 0),
	}
	if _, _, err := coordinator.Step(ctx, "cluster-a", "inference", input); err != nil {
		t.Fatal(err)
	}
	if input[0].InstanceID != "worker-2" || input[1].InstanceID != "worker-1" {
		t.Fatalf("Step memutasi urutan slice pemanggil: %q, %q", input[0].InstanceID, input[1].InstanceID)
	}
}
