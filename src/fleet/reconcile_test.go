package fleet_test

import (
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

func kinds(actions []fleet.Action) []fleet.ActionKind {
	out := make([]fleet.ActionKind, len(actions))
	for i, a := range actions {
		out[i] = a.Kind
	}
	return out
}

func TestPolicyValidationAndBackoff(t *testing.T) {
	policy := fleet.DefaultReconcilePolicy("controller-1")
	if err := policy.Validate(); err != nil {
		t.Fatalf("policy default ditolak: %v", err)
	}
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 16 * time.Second}
	for attempt := uint32(1); attempt <= 5; attempt++ {
		got, err := policy.BackoffForAttempt(attempt)
		if err != nil {
			t.Fatal(err)
		}
		if got != want[attempt-1] {
			t.Fatalf("attempt %d backoff = %v, ingin %v", attempt, got, want[attempt-1])
		}
	}
	if _, err := policy.BackoffForAttempt(0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("attempt 0: err = %v", err)
	}
	if _, err := policy.BackoffForAttempt(6); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("attempt di atas MaxAttempts: err = %v", err)
	}
	// Cap pada MaxBackoff: base 20s, max 30s -> attempt 2 berhenti di 30s.
	capped := fleet.ReconcilePolicy{
		OwnerID: "controller-1", MaxAttempts: 4,
		BaseBackoff: 20 * time.Second, MaxBackoff: 30 * time.Second,
		ActionDeadline: time.Minute,
	}
	got, err := capped.BackoffForAttempt(4)
	if err != nil || got != 30*time.Second {
		t.Fatalf("backoff cap = %v, %v; ingin 30s", got, err)
	}
	invalid := []fleet.ReconcilePolicy{
		{OwnerID: "", MaxAttempts: 1, BaseBackoff: time.Second, MaxBackoff: time.Second, ActionDeadline: time.Second},
		{OwnerID: "c", MaxAttempts: 0, BaseBackoff: time.Second, MaxBackoff: time.Second, ActionDeadline: time.Second},
		{OwnerID: "c", MaxAttempts: 33, BaseBackoff: time.Second, MaxBackoff: time.Second, ActionDeadline: time.Second},
		{OwnerID: "c", MaxAttempts: 1, BaseBackoff: 0, MaxBackoff: time.Second, ActionDeadline: time.Second},
		{OwnerID: "c", MaxAttempts: 1, BaseBackoff: 2 * time.Second, MaxBackoff: time.Second, ActionDeadline: time.Second},
		{OwnerID: "c", MaxAttempts: 1, BaseBackoff: time.Second, MaxBackoff: time.Second, ActionDeadline: 0},
		{OwnerID: "c", MaxAttempts: 1, BaseBackoff: time.Second, MaxBackoff: time.Second, ActionDeadline: time.Hour},
	}
	for i, p := range invalid {
		if err := p.Validate(); err == nil {
			t.Fatalf("policy invalid #%d lolos validasi", i)
		}
	}
}

func TestPlanCreatesMissingInstances(t *testing.T) {
	actions, err := fleet.Plan(validDesired(), nil, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionCreateInstance, fleet.ActionCreateInstance}) {
		t.Fatalf("kinds = %v", got)
	}
	if actions[0].IdempotencyKey == actions[1].IdempotencyKey {
		t.Fatal("kunci idempotensi create harus unik per ordinal")
	}
	for _, a := range actions {
		if a.OwnerID != "controller-1" || a.DesiredGeneration != 3 || a.Deadline != 2*time.Minute || a.MaxAttempts != 5 {
			t.Fatalf("aksi tidak membawa policy/generation: %+v", a)
		}
		if !a.DesiredRevision.Equal(validRevision()) {
			t.Fatalf("aksi create tanpa revisi desired: %+v", a.DesiredRevision)
		}
	}
}

func TestPlanConvergedIsEmpty(t *testing.T) {
	observed := []fleet.ObservedState{validObserved("worker-1"), validObserved("worker-2")}
	actions, err := fleet.Plan(validDesired(), observed, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 0 {
		t.Fatalf("keadaan konvergen harus tanpa aksi, got %v", kinds(actions))
	}
}

func TestPlanUpdatesDriftedInstance(t *testing.T) {
	drifted := validObserved("worker-1")
	drifted.Revision.ConfigRevision = "cfg-6"
	observed := []fleet.ObservedState{drifted, validObserved("worker-2")}
	actions, err := fleet.Plan(validDesired(), observed, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionUpdateInstance}) {
		t.Fatalf("kinds = %v", got)
	}
	if actions[0].InstanceID != "worker-1" {
		t.Fatalf("target update = %q", actions[0].InstanceID)
	}
	// Generation diakui tertinggal dengan revisi sama juga drift.
	staleGen := validObserved("worker-1")
	staleGen.Generation = 2
	actions, err = fleet.Plan(validDesired(), []fleet.ObservedState{staleGen, validObserved("worker-2")}, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionUpdateInstance}) {
		t.Fatalf("generation basi: kinds = %v", got)
	}
}

func TestPlanHoldsQuarantinedAndDrainingDrift(t *testing.T) {
	quarantined := validObserved("worker-1")
	quarantined.Lifecycle = fleet.LifecycleQuarantined
	quarantined.Revision.ConfigRevision = "cfg-6"
	draining := validObserved("worker-2")
	draining.Lifecycle = fleet.LifecycleDraining
	draining.Revision.ConfigRevision = "cfg-6"
	actions, err := fleet.Plan(validDesired(), []fleet.ObservedState{quarantined, draining}, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionHoldInstance, fleet.ActionHoldInstance}) {
		t.Fatalf("kinds = %v (quarantined/draining drift tidak boleh update)", got)
	}
}

func TestPlanRetiresExcessWorstFirst(t *testing.T) {
	desired := validDesired()
	desired.Groups[0].Replicas = 1
	failed := validObserved("worker-z")
	failed.Lifecycle = fleet.LifecycleFailed
	actions, err := fleet.Plan(desired, []fleet.ObservedState{validObserved("worker-a"), failed}, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionRetireInstance}) {
		t.Fatalf("kinds = %v", got)
	}
	if actions[0].InstanceID != "worker-z" {
		t.Fatalf("yang pensiun harus instance failed (worker-z), got %q", actions[0].InstanceID)
	}
}

func TestPlanRetiresRemovedGroupAndReplacesRetired(t *testing.T) {
	desired := validDesired()
	desired.Groups[0].Replicas = 1
	retired := validObserved("worker-old")
	retired.Lifecycle = fleet.LifecycleRetired
	stray := validObserved("worker-stray")
	stray.GroupID = "legacy"
	actions, err := fleet.Plan(desired, []fleet.ObservedState{retired, stray}, fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		t.Fatal(err)
	}
	// inference: 1 slot kosong -> create. legacy: tidak diinginkan -> retire.
	if got := kinds(actions); !reflect.DeepEqual(got, []fleet.ActionKind{fleet.ActionCreateInstance, fleet.ActionRetireInstance}) {
		t.Fatalf("kinds = %v", got)
	}
	if actions[1].GroupID != "legacy" || actions[1].InstanceID != "worker-stray" {
		t.Fatalf("target retire salah: %+v", actions[1])
	}
}

func TestPlanDeterministicAndValidatesInputs(t *testing.T) {
	policy := fleet.DefaultReconcilePolicy("controller-1")
	drifted := validObserved("worker-2")
	drifted.Revision.BinaryVersion = "v1.2.2"
	observed := []fleet.ObservedState{validObserved("worker-1"), drifted}
	first, err := fleet.Plan(validDesired(), observed, policy)
	if err != nil {
		t.Fatal(err)
	}
	reversed := []fleet.ObservedState{observed[1], observed[0]}
	second, err := fleet.Plan(validDesired(), reversed, policy)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("plan tidak deterministik terhadap urutan input:\n%v\n%v", first, second)
	}
	// Cluster mismatch.
	other := validObserved("worker-9")
	other.ClusterID = "cluster-b"
	if _, err := fleet.Plan(validDesired(), []fleet.ObservedState{other}, policy); !errors.Is(err, fleet.ErrClusterMismatch) {
		t.Fatalf("cluster mismatch: err = %v", err)
	}
	// Duplikat instance.
	dup := []fleet.ObservedState{validObserved("worker-1"), validObserved("worker-1")}
	if _, err := fleet.Plan(validDesired(), dup, policy); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplikat instance: err = %v", err)
	}
	// Policy invalid ditolak sebelum rencana apa pun.
	if _, err := fleet.Plan(validDesired(), nil, fleet.ReconcilePolicy{}); err == nil {
		t.Fatal("policy kosong harus ditolak")
	}
}
