package fleet_test

import (
	"context"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/fleet"
)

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
