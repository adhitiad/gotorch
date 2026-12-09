package fleet_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/fleet"
)

type recoveryAuditCollector struct {
	mu     sync.Mutex
	events []fleet.RecoveryAuditEvent
}

func (c *recoveryAuditCollector) sink(e fleet.RecoveryAuditEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, e)
}

func (c *recoveryAuditCollector) has(action, outcome string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range c.events {
		if e.Action == action && e.Outcome == outcome {
			return true
		}
	}
	return false
}

func recoveryPolicy() fleet.RecoveryPolicy {
	return fleet.RecoveryPolicy{
		Failure:                    fleet.DefaultFailurePolicy(),
		QuarantineAfterConsecutive: 3,
		RequalifyHealthyStreak:     2,
		RetryMaxAttempts:           3,
		RetryWindow:                10 * time.Minute,
		RetryBaseBackoff:           time.Second,
		RetryMaxBackoff:            4 * time.Second,
		MaxOperations:              4,
	}
}

func recoveryFixture(t *testing.T) (*fleet.FailureCoordinator, *fakeClock, *recoveryAuditCollector) {
	t.Helper()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	collector := &recoveryAuditCollector{}
	coordinator, err := fleet.NewFailureCoordinator(recoveryPolicy(), fleet.RecoveryOptions{
		Now: clock.Now, AuditSink: collector.sink,
	})
	if err != nil {
		t.Fatal(err)
	}
	return coordinator, clock, collector
}

func healthyObservation(at time.Time) fleet.FailureObservation {
	return fleet.FailureObservation{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		Process: fleet.ProcessAlive, ProcessReachable: true,
		Worker:  fleet.ReadinessReady,
		ModelID: "chat-model", ModelRevision: "rev-a", ModelState: fleet.ModelReadinessReady,
		LastHeartbeatAt: at.Add(-time.Second),
		ResponseLatency: 100 * time.Millisecond,
		ObservedAt:      at,
	}
}

func hasEvidence(assessment fleet.FailureAssessment, code string) bool {
	for _, e := range assessment.Evidence {
		if e == code {
			return true
		}
	}
	return false
}

func TestClassifyFailureDistinguishesKinds(t *testing.T) {
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	now := clock.Now()
	policy := fleet.DefaultFailurePolicy()
	cases := map[string]struct {
		mutate func(*fleet.FailureObservation)
		kind   fleet.FailureKind
		action fleet.RecommendedAction
	}{
		"sehat": {
			kind: fleet.FailureNone, action: fleet.ActionNone,
		},
		"crash": {
			mutate: func(o *fleet.FailureObservation) { o.Process = fleet.ProcessDead; o.ProcessReachable = false },
			kind:   fleet.FailureCrash, action: fleet.ActionReRegister,
		},
		"partition remote sunyi": {
			mutate: func(o *fleet.FailureObservation) {
				o.Process = fleet.ProcessUnknown
				o.ProcessReachable = false
				o.LastHeartbeatAt = now.Add(-5 * time.Minute)
			},
			kind: fleet.FailurePartition, action: fleet.ActionIsolate,
		},
		"slow berulang": {
			mutate: func(o *fleet.FailureObservation) { o.ResponseLatency = 10 * time.Second; o.SlowSamples = 5 },
			kind:   fleet.FailureSlow, action: fleet.ActionWait,
		},
		"lonjakan latensi tunggal belum vonis": {
			mutate: func(o *fleet.FailureObservation) { o.ResponseLatency = 10 * time.Second; o.SlowSamples = 1 },
			kind:   fleet.FailureIndeterminate, action: fleet.ActionWait,
		},
		"model unloaded pada proses sehat": {
			mutate: func(o *fleet.FailureObservation) { o.ModelState = fleet.ModelReadinessUnloaded },
			kind:   fleet.FailureUnhealthyModel, action: fleet.ActionQuarantine,
		},
		"draining bukan kegagalan walau model unloaded": {
			mutate: func(o *fleet.FailureObservation) { o.Draining = true; o.ModelState = fleet.ModelReadinessUnloaded },
			kind:   fleet.FailureNone, action: fleet.ActionNone,
		},
		"heartbeat basi tetapi terjangkau": {
			mutate: func(o *fleet.FailureObservation) { o.LastHeartbeatAt = now.Add(-5 * time.Minute) },
			kind:   fleet.FailureIndeterminate, action: fleet.ActionWait,
		},
		"worker belum siap": {
			mutate: func(o *fleet.FailureObservation) { o.Worker = fleet.ReadinessNotReady },
			kind:   fleet.FailureIndeterminate, action: fleet.ActionWait,
		},
		"model loading": {
			mutate: func(o *fleet.FailureObservation) { o.ModelState = fleet.ModelReadinessLoading },
			kind:   fleet.FailureIndeterminate, action: fleet.ActionWait,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			observation := healthyObservation(now)
			if tc.mutate != nil {
				tc.mutate(&observation)
			}
			assessment, err := fleet.ClassifyFailure(observation, policy, now)
			if err != nil {
				t.Fatal(err)
			}
			if assessment.Kind != tc.kind || assessment.Action != tc.action {
				t.Fatalf("kind/action = %q/%q, ingin %q/%q (evidence %v)", assessment.Kind, assessment.Action, tc.kind, tc.action, assessment.Evidence)
			}
		})
	}
	// Bukti kunci per jenis.
	crash := healthyObservation(now)
	crash.Process = fleet.ProcessDead
	assessment, _ := fleet.ClassifyFailure(crash, policy, now)
	if !hasEvidence(assessment, fleet.EvidenceProcessDead) {
		t.Fatalf("crash tanpa evidence process-dead: %v", assessment.Evidence)
	}
	partition := healthyObservation(now)
	partition.Process = fleet.ProcessUnknown
	partition.ProcessReachable = false
	partition.LastHeartbeatAt = now.Add(-5 * time.Minute)
	assessment, _ = fleet.ClassifyFailure(partition, policy, now)
	if !hasEvidence(assessment, fleet.EvidenceHeartbeatStale) || !hasEvidence(assessment, fleet.EvidenceUnreachable) {
		t.Fatalf("partition tanpa evidence kunci: %v", assessment.Evidence)
	}
	// Policy nol ditolak.
	if _, err := fleet.ClassifyFailure(healthyObservation(now), fleet.FailurePolicy{}, now); err == nil {
		t.Fatal("policy nol harus ditolak")
	}
}

func crashAssessment(at time.Time) fleet.FailureAssessment {
	return fleet.FailureAssessment{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		ModelID: "chat-model", ModelRevision: "rev-a",
		Kind: fleet.FailureCrash, Action: fleet.ActionReRegister,
		AssessedAt: at,
	}
}

func TestFailureEscalationQuarantinesAfterThreshold(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, audit := recoveryFixture(t)
	now := clock.Now()

	for i := 1; i <= 2; i++ {
		record, err := coordinator.RecordAssessment(ctx, crashAssessment(now))
		if err != nil {
			t.Fatal(err)
		}
		if record.Consecutive != i || record.Quarantined {
			t.Fatalf("record %d salah: %+v", i, record)
		}
	}
	record, err := coordinator.RecordAssessment(ctx, crashAssessment(now))
	if err != nil {
		t.Fatal(err)
	}
	if record.Consecutive != 3 || !record.Quarantined {
		t.Fatalf("ambang ketiga harus karantina: %+v", record)
	}
	if !coordinator.Ledger().Active("cluster-a", "inference", "worker-1") {
		t.Fatal("ledger harus aktif sesudah eskalasi")
	}
	if !audit.has("fleet.quarantine.escalate", "error") {
		t.Fatal("audit eskalasi tidak terekam")
	}

	// Sehat mereset streak tetapi TIDAK membersihkan karantina.
	if err := coordinator.RecordHealthy(ctx, "cluster-a", "inference", "worker-1", now); err != nil {
		t.Fatal(err)
	}
	if !coordinator.Ledger().Active("cluster-a", "inference", "worker-1") {
		t.Fatal("RecordHealthy tidak boleh membersihkan karantina")
	}
	record, err = coordinator.RecordAssessment(ctx, crashAssessment(now))
	if err != nil {
		t.Fatal(err)
	}
	if record.Consecutive != 1 {
		t.Fatalf("streak harus reset oleh sehat: %+v", record)
	}
}

func TestRequalifyPolicyAndOperatorPaths(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, audit := recoveryFixture(t)
	now := clock.Now()
	for i := 0; i < 3; i++ {
		if _, err := coordinator.RecordAssessment(ctx, crashAssessment(now)); err != nil {
			t.Fatal(err)
		}
	}
	healthy := fleet.FailureAssessment{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		ModelID: "chat-model", ModelRevision: "rev-a",
		Kind: fleet.FailureNone, AssessedAt: now,
	}
	// Streak policy belum cukup.
	if _, err := coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		HealthyStreak: 1, LatestKind: fleet.FailureNone, LatestAssessedAt: now,
	}); !errors.Is(err, fleet.ErrRequalificationDenied) {
		t.Fatalf("streak kurang: err = %v", err)
	}
	// Vonis terakhir bukan sehat.
	if _, err := coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		HealthyStreak: 5, LatestKind: fleet.FailureCrash, LatestAssessedAt: now,
	}); !errors.Is(err, fleet.ErrRequalificationDenied) {
		t.Fatalf("latest crash: err = %v", err)
	}
	// Vonis sehat basi (jam maju melewati heartbeat timeout 30s).
	clock.Advance(2 * time.Minute)
	if _, err := coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		HealthyStreak: 5, LatestKind: fleet.FailureNone, LatestAssessedAt: now,
	}); !errors.Is(err, fleet.ErrRequalificationDenied) {
		t.Fatalf("latest basi: err = %v", err)
	}
	// Jalur policy segar lolos dan membersihkan.
	now = clock.Now()
	healthy.AssessedAt = now
	cleared, err := coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		HealthyStreak: 2, LatestKind: fleet.FailureNone, LatestAssessedAt: now,
	})
	if err != nil {
		t.Fatal(err)
	}
	if cleared.Active {
		t.Fatal("karantina harus bersih sesudah requalify policy")
	}
	if !audit.has("fleet.requalify", "ok") {
		t.Fatal("audit requalify tidak terekam")
	}

	// Eskalasi ulang lalu jalur operator.
	for i := 0; i < 3; i++ {
		if _, err := coordinator.RecordAssessment(ctx, crashAssessment(now)); err != nil {
			t.Fatal(err)
		}
	}
	cleared, err = coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		OperatorApproved: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if cleared.Active {
		t.Fatal("jalur operator harus membersihkan")
	}
	if _, err := coordinator.Requalify(ctx, fleet.RequalificationRequest{
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-9",
		OperatorApproved: true,
	}); !errors.Is(err, fleet.ErrQuarantineNotFound) {
		t.Fatalf("requalify tak dikenal: err = %v", err)
	}
}

func TestAssessAndRecordIntegration(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	observation := healthyObservation(clock.Now())
	observation.Process = fleet.ProcessDead
	assessment, record, err := coordinator.AssessAndRecord(ctx, observation)
	if err != nil {
		t.Fatal(err)
	}
	if assessment.Kind != fleet.FailureCrash || record.Consecutive != 1 {
		t.Fatalf("integrasi salah: %+v %+v", assessment, record)
	}
}

func testDigest(marker byte) string {
	return strings.Repeat(string(marker), 64)
}
