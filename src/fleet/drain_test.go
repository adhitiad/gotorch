package fleet_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

func drainPolicy(action fleet.DrainTimeoutAction) fleet.RolloutPolicy {
	return fleet.RolloutPolicy{
		MaxSurge: 1, MaxUnavailable: 1,
		DrainTimeout: 5 * time.Minute, OnDrainTimeout: action,
	}
}

func TestDrainLifecycleAndResourceReleaseGate(t *testing.T) {
	ctx := context.Background()
	coordinator, _, audit := rolloutFixture(t, drainPolicy(fleet.DrainTimeoutFailRemaining))

	record, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1",
		fleet.SessionLoad{Active: 2, Streaming: 1})
	if err != nil {
		t.Fatal(err)
	}
	if record.State != fleet.DrainStateDraining || !coordinator.Draining("cluster-a", "inference", "worker-1") {
		t.Fatalf("harus draining: %+v", record)
	}
	models := []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}}
	if _, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", models, 1<<20); !errors.Is(err, fleet.ErrResourceReleaseBlocked) {
		t.Fatalf("release sebelum cleanup harus blocked: err = %v", err)
	}

	record, err = coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: 1})
	if err != nil {
		t.Fatal(err)
	}
	if record.State != fleet.DrainStateDraining {
		t.Fatalf("satu sesi tersisa tidak boleh complete: %+v", record)
	}
	record, err = coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{})
	if err != nil {
		t.Fatal(err)
	}
	if record.State != fleet.DrainStateCompleted || !record.SessionsCleaned || coordinator.Draining("cluster-a", "inference", "worker-1") {
		t.Fatalf("load nol harus complete: %+v", record)
	}

	release, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", models, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if release.KVBytes != 1<<20 || len(release.Models) != 1 || release.ViaDrainState != fleet.DrainStateCompleted {
		t.Fatalf("release salah: %+v", release)
	}
	again, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", models, 1<<20)
	if err != nil || !again.ReleasedAt.Equal(release.ReleasedAt) {
		t.Fatalf("release kedua harus idempoten: %+v %v", again, err)
	}
	if !audit.has("fleet.drain.start", "ok") || !audit.has("fleet.drain.complete", "ok") || !audit.has("fleet.resource.release", "ok") {
		t.Fatal("audit drain/release tidak lengkap")
	}
}

func TestDrainTimeoutFailRemainingIsExplicit(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, audit := rolloutFixture(t, drainPolicy(fleet.DrainTimeoutFailRemaining))
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: 3}); err != nil {
		t.Fatal(err)
	}
	clock.Advance(10 * time.Minute)
	record, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: 2, Streaming: 1})
	if err != nil {
		t.Fatal(err)
	}
	if record.State != fleet.DrainStateTimedOutFailed || record.TerminatedSessions != 3 {
		t.Fatalf("timeout harus fail-remaining dengan hitungan eksplisit: %+v", record)
	}
	if !audit.has("fleet.drain.timeout", "error") {
		t.Fatal("audit timeout tidak terekam")
	}
	models := []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}}
	if _, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", models, 0); !errors.Is(err, fleet.ErrResourceReleaseBlocked) {
		t.Fatalf("release sebelum cleanup sesudah timeout harus blocked: err = %v", err)
	}
	// Executor membatalkan sesi tersisa lalu mengonfirmasi bersih.
	record, err = coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{})
	if err != nil {
		t.Fatal(err)
	}
	if !record.SessionsCleaned || record.State != fleet.DrainStateTimedOutFailed {
		t.Fatalf("cleanup sesudah timeout harus tercatat: %+v", record)
	}
	release, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", models, 0)
	if err != nil {
		t.Fatal(err)
	}
	if release.ViaDrainState != fleet.DrainStateTimedOutFailed {
		t.Fatalf("release harus menandai via timeout: %+v", release)
	}
}

func TestDrainTimeoutAbortReturnsInstance(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := rolloutFixture(t, drainPolicy(fleet.DrainTimeoutAbort))
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: 2}); err != nil {
		t.Fatal(err)
	}
	clock.Advance(10 * time.Minute)
	expired, err := coordinator.ExpireDrains(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(expired) != 1 || expired[0].State != fleet.DrainStateTimedOutAborted || expired[0].TerminatedSessions != 0 {
		t.Fatalf("expire harus abort tanpa terminasi: %+v", expired)
	}
	if coordinator.Draining("cluster-a", "inference", "worker-1") {
		t.Fatal("instance abort tidak boleh tetap draining")
	}
	if _, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1", nil, 0); !errors.Is(err, fleet.ErrResourceReleaseBlocked) {
		t.Fatalf("release sesudah abort harus blocked: err = %v", err)
	}
}

func TestDrainErrorsAndInvalidTransitions(t *testing.T) {
	ctx := context.Background()
	coordinator, _, _ := rolloutFixture(t, drainPolicy(fleet.DrainTimeoutAbort))

	if _, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-x", fleet.SessionLoad{}); !errors.Is(err, fleet.ErrDrainNotFound) {
		t.Fatalf("update tanpa drain: err = %v", err)
	}
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: -1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("load negatif: err = %v", err)
	}
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{Active: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{}); !errors.Is(err, fleet.ErrDrainAlreadyActive) {
		t.Fatalf("drain ganda aktif: err = %v", err)
	}
	// Nol langsung complete pada Start.
	record, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-2", fleet.SessionLoad{})
	if err != nil {
		t.Fatal(err)
	}
	if record.State != fleet.DrainStateCompleted {
		t.Fatalf("drain beban nol harus langsung complete: %+v", record)
	}
	// Sesi muncul lagi sesudah complete: pelanggaran invarian admission.
	if _, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-2", fleet.SessionLoad{Active: 1}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("sesi muncul sesudah complete: err = %v", err)
	}
	// Release tanpa drain sama sekali blocked.
	if _, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-9", nil, 0); !errors.Is(err, fleet.ErrResourceReleaseBlocked) {
		t.Fatalf("release tanpa drain: err = %v", err)
	}
}
