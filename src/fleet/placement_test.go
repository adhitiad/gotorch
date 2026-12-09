package fleet_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/registry"
)

func reportFor(at time.Time, instanceID string) fleet.CapabilityReport {
	report := validReport(at)
	report.InstanceID = instanceID
	return report
}

func readinessFor(at time.Time, instanceID string) fleet.ReadinessSnapshot {
	snapshot := validReadiness(at)
	snapshot.InstanceID = instanceID
	return snapshot
}

func reasonOf(worker fleet.IneligibleWorker, code string) bool {
	for _, reason := range worker.Reasons {
		if reason == code {
			return true
		}
	}
	return false
}

func TestEligibleWorkersFiltersStaleIncompatibleAndUnready(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	now := clock.Now()

	loading := readinessFor(now, "worker-2")
	loading.Models[0].State = fleet.ModelReadinessLoading
	incompatibleReport := reportFor(now, "worker-3")
	incompatibleReport.Architecture = "mistral"
	otherModel := reportFor(now, "worker-5")
	otherModel.ModelID = "embed-model"
	otherModelRevisionNeeded := readinessFor(now, "worker-5")
	otherModelRevisionNeeded.Models = []fleet.ModelReadiness{
		{ModelID: "embed-model", Revision: "rev-a", State: fleet.ModelReadinessReady},
	}

	reports := []fleet.CapabilityReport{
		reportFor(now, "worker-1"),
		reportFor(now, "worker-2"),
		incompatibleReport,
		reportFor(now, "worker-4"), // tanpa readiness
		otherModel,
	}
	readiness := []fleet.ReadinessSnapshot{
		readinessFor(now, "worker-1"),
		loading,
		readinessFor(now, "worker-3"),
		otherModelRevisionNeeded,
	}
	query := fleet.PlacementQuery{
		ModelID: "chat-model", ModelRevision: "rev-a",
		Platform: "linux/amd64", MinContextLimit: 4096,
	}
	candidates, ineligible, err := reconciler.EligibleWorkers(ctx, reports, readiness, query)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 1 || candidates[0].InstanceID != "worker-1" {
		t.Fatalf("candidates = %+v", candidates)
	}
	byInstance := make(map[string]fleet.IneligibleWorker)
	for _, worker := range ineligible {
		byInstance[worker.InstanceID] = worker
	}
	if len(byInstance) != 4 {
		t.Fatalf("ineligible = %+v", ineligible)
	}
	if !reasonOf(byInstance["worker-2"], fleet.ReasonModelNotReady) {
		t.Fatalf("worker-2 harus model-not-ready: %+v", byInstance["worker-2"])
	}
	if !reasonOf(byInstance["worker-3"], fleet.ReasonManifestIncompatible) || !byInstance["worker-3"].Quarantine {
		t.Fatalf("worker-3 harus incompatible+quarantine: %+v", byInstance["worker-3"])
	}
	if !reasonOf(byInstance["worker-4"], fleet.ReasonMissingReadiness) || byInstance["worker-4"].Quarantine {
		t.Fatalf("worker-4 harus missing-readiness tanpa karantina: %+v", byInstance["worker-4"])
	}
	if !reasonOf(byInstance["worker-5"], fleet.ReasonQueryMismatch) {
		t.Fatalf("worker-5 harus query-mismatch: %+v", byInstance["worker-5"])
	}
	if !reconciler.Ledger().Active("cluster-a", "inference", "worker-3") {
		t.Fatal("placement harus mencatat worker tak kompatibel ke ledger karantina")
	}
}

func TestQuarantineRequiresExplicitClear(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	now := clock.Now()

	bad := reportFor(now, "worker-1")
	bad.Architecture = "mistral"
	verdict, err := reconciler.ReconcileAndRecord(ctx, bad, readinessFor(now, "worker-1"))
	if err != nil {
		t.Fatal(err)
	}
	if !verdict.Quarantine {
		t.Fatal("verdict harus meminta karantina")
	}
	record, ok := reconciler.Ledger().Record("cluster-a", "inference", "worker-1")
	if !ok || !record.Active || record.Count != 1 {
		t.Fatalf("record karantina salah: %+v %v", record, ok)
	}

	// Report diperbaiki tetapi karantina aktif tetap menyingkirkan worker.
	fixed := reportFor(now, "worker-1")
	verdict, err = reconciler.Reconcile(ctx, fixed, readinessFor(now, "worker-1"))
	if err != nil {
		t.Fatal(err)
	}
	if verdict.Eligible || !reasonOf(fleet.IneligibleWorker{Reasons: verdict.Reasons}, fleet.ReasonQuarantined) {
		t.Fatalf("karantina aktif harus tetap memblokir: %+v", verdict)
	}

	// Clear eksplisit (rekualifikasi) membuka kembali eligibility.
	cleared, err := reconciler.Ledger().Clear("cluster-a", "inference", "worker-1")
	if err != nil {
		t.Fatal(err)
	}
	if cleared.Active || cleared.ClearedAt.IsZero() {
		t.Fatalf("clear salah: %+v", cleared)
	}
	again, err := reconciler.Ledger().Clear("cluster-a", "inference", "worker-1")
	if err != nil || !again.ClearedAt.Equal(cleared.ClearedAt) {
		t.Fatalf("clear idempoten berubah: %+v %v", again, err)
	}
	verdict, err = reconciler.Reconcile(ctx, fixed, readinessFor(now, "worker-1"))
	if err != nil {
		t.Fatal(err)
	}
	if !verdict.Eligible {
		t.Fatalf("sesudah clear harus eligible: %+v", verdict)
	}
	if _, err := reconciler.Ledger().Clear("cluster-a", "inference", "worker-x"); !errors.Is(err, fleet.ErrQuarantineNotFound) {
		t.Fatalf("clear tak dikenal: err = %v", err)
	}
}

func TestPlacementPolicyDeniesAndErrorsPropagate(t *testing.T) {
	ctx := context.Background()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	now := clock.Now()
	source, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest()})
	if err != nil {
		t.Fatal(err)
	}
	reconciler, err := fleet.NewCapabilityReconciler(source, fleet.CapabilityOptions{
		Now: clock.Now,
		Policy: fleet.PlacementPolicyFunc(func(_ context.Context, verdict fleet.CapabilityVerdict) (bool, error) {
			return verdict.InstanceID != "worker-1", nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	query := fleet.PlacementQuery{ModelID: "chat-model"}
	candidates, ineligible, err := reconciler.EligibleWorkers(ctx,
		[]fleet.CapabilityReport{reportFor(now, "worker-1"), reportFor(now, "worker-2")},
		[]fleet.ReadinessSnapshot{readinessFor(now, "worker-1"), readinessFor(now, "worker-2")},
		query)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 1 || candidates[0].InstanceID != "worker-2" {
		t.Fatalf("candidates = %+v", candidates)
	}
	if len(ineligible) != 1 || !reasonOf(ineligible[0], fleet.ReasonPolicyDenied) || ineligible[0].Quarantine {
		t.Fatalf("ineligible = %+v", ineligible)
	}

	failing, err := fleet.NewCapabilityReconciler(source, fleet.CapabilityOptions{
		Now: clock.Now,
		Policy: fleet.PlacementPolicyFunc(func(context.Context, fleet.CapabilityVerdict) (bool, error) {
			return true, errors.New("policy store down")
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := failing.EligibleWorkers(ctx,
		[]fleet.CapabilityReport{reportFor(now, "worker-1")},
		[]fleet.ReadinessSnapshot{readinessFor(now, "worker-1")},
		query); err == nil {
		t.Fatal("error policy harus membatalkan placement, bukan dianggap izin")
	}
}

func TestEligibleWorkersInputIntegrity(t *testing.T) {
	ctx := context.Background()
	reconciler, clock := capabilityFixture(t)
	now := clock.Now()
	query := fleet.PlacementQuery{ModelID: "chat-model"}

	dupReports := []fleet.CapabilityReport{reportFor(now, "worker-1"), reportFor(now, "worker-1")}
	if _, _, err := reconciler.EligibleWorkers(ctx, dupReports, nil, query); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("report duplikat: err = %v", err)
	}
	dupReadiness := []fleet.ReadinessSnapshot{readinessFor(now, "worker-1"), readinessFor(now, "worker-1")}
	if _, _, err := reconciler.EligibleWorkers(ctx, nil, dupReadiness, query); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("readiness duplikat: err = %v", err)
	}
	if _, _, err := reconciler.EligibleWorkers(ctx, nil, nil, fleet.PlacementQuery{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("query tanpa model: err = %v", err)
	}
	if _, err := fleet.NewCapabilityReconciler(nil, fleet.CapabilityOptions{}); err == nil {
		t.Fatal("sumber manifest nil harus ditolak")
	}
}
