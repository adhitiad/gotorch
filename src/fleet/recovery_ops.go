package fleet

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// RecoveryPermit adalah izin pemulihan terbatas untuk satu
// operationID. IdempotencyKey stabil untuk operationID+attempt yang
// sama dan wajib diteruskan executor ke operasi sisi-efek (workflow
// resume, re-registrasi) agar duplikat jaringan tidak menggandakan
// efek. Permit tidak menjanjikan exactly-once (lihat FailureCoordinator).
type RecoveryPermit struct {
	OperationID    string        `json:"operation_id"`
	ClusterID      string        `json:"cluster_id"`
	GroupID        string        `json:"group_id"`
	InstanceID     string        `json:"instance_id"`
	Operation      string        `json:"operation"`
	Attempt        int           `json:"attempt"`
	IdempotencyKey string        `json:"idempotency_key"`
	Backoff        time.Duration `json:"backoff"`
	CheckpointID   string        `json:"checkpoint_id,omitempty"`
	Completed      bool          `json:"completed"`
}

// acquireRetryLocked mengonsumsi satu slot budget percobaan ulang
// untuk (instance, operationKind) dalam jendela geser. Pemanggil
// memegang c.mu. attempt adalah nomor urut dalam jendela (mulai 1).
func (c *FailureCoordinator) acquireRetryLocked(instanceKey, operationKind string, now time.Time) (int, error) {
	key := instanceKey + "|" + operationKind
	cutoff := now.Add(-c.policy.RetryWindow)
	kept := c.retryTimes[key][:0]
	for _, at := range c.retryTimes[key] {
		if at.After(cutoff) {
			kept = append(kept, at)
		}
	}
	if len(kept) >= c.policy.RetryMaxAttempts {
		c.retryTimes[key] = kept
		return 0, fmt.Errorf("%w: instance %q operation %q", ErrRetryBudgetExhausted, instanceKey, operationKind)
	}
	kept = append(kept, now)
	c.retryTimes[key] = kept
	return len(kept), nil
}

// BeginRecovery menerbitkan permit re-registrasi/pemulihan untuk
// instance yang assessment-nya crash atau unhealthy_model, dengan
// budget percobaan ulang dan dedup operationID sekaligus.
//
// Penolakan eksplisit (bukan error diam-diam): partition tidak pernah
// menerima permit (instance tak terjangkau; aksi dari sisi ini hanya
// akan menggandakan efek saat partition pulih), slow menunggu
// (permit re-register tidak sesuai untuk worker lambat), none/
// indeterminate tidak punya kegagalan yang dipulihkan, instance
// terkarantina wajib rekualifikasi dulu (Requalify), dan assessment
// yang basi atau dari masa depan di luar skew ditolak.
func (c *FailureCoordinator) BeginRecovery(ctx context.Context, assessment FailureAssessment, operationID, payloadDigest, checkpointID string) (RecoveryPermit, error) {
	if err := checkContext(ctx); err != nil {
		return RecoveryPermit{}, err
	}
	if err := assessment.Kind.Validate(); err != nil {
		return RecoveryPermit{}, err
	}
	if !validID(assessment.ClusterID) || !validID(assessment.GroupID) || !validID(assessment.InstanceID) || !validID(operationID) {
		return RecoveryPermit{}, fmt.Errorf("%w: invalid cluster, group, instance, or operation id", errs.ErrInvalidArgument)
	}
	if !validPayloadDigest(payloadDigest) {
		return RecoveryPermit{}, fmt.Errorf("%w: payload digest must be sha256 hex", errs.ErrInvalidArgument)
	}
	if checkpointID != "" && !validID(checkpointID) {
		return RecoveryPermit{}, fmt.Errorf("%w: invalid checkpoint id %q", errs.ErrInvalidArgument, checkpointID)
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	instanceKey := enrollmentKey(assessment.ClusterID, assessment.GroupID, assessment.InstanceID)
	deny := func(reason string, err error) (RecoveryPermit, error) {
		c.emit(RecoveryAuditEvent{
			Time: now, Action: "fleet.recovery.begin",
			ClusterID: assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
			Kind: string(assessment.Kind), OperationID: operationID, Outcome: "denied", Reason: reason,
		})
		return RecoveryPermit{}, err
	}

	fingerprint := operationFingerprint(instanceKey, "re_register", payloadDigest)
	if existing, ok := c.operations[operationID]; ok {
		if existing.fingerprint != fingerprint || !existing.hasPermit {
			return deny("operation-conflict", fmt.Errorf("%w: operation %q", ErrOperationConflict, operationID))
		}
		permit := existing.permit
		permit.Completed = existing.completed
		return permit, nil
	}
	// Assessment basi atau dari masa depan di luar skew ditolak:
	// permit recovery hanya boleh lahir dari bukti kegagalan segar.
	if assessment.AssessedAt.IsZero() ||
		now.Sub(assessment.AssessedAt) > c.policy.Failure.HeartbeatTimeout ||
		assessment.AssessedAt.After(now.Add(maxClockSkew)) {
		return deny("assessment-stale", fmt.Errorf("%w: assessment for instance %q is stale or from the future", ErrRecoveryDenied, assessment.InstanceID))
	}
	if c.ledger.Active(assessment.ClusterID, assessment.GroupID, assessment.InstanceID) {
		return deny("quarantined", fmt.Errorf("%w: instance %q is quarantined; requalify first", ErrRecoveryDenied, assessment.InstanceID))
	}
	switch assessment.Kind {
	case FailureCrash, FailureUnhealthyModel:
		// Jalur re-registrasi yang diizinkan.
	case FailurePartition:
		return deny("partition", fmt.Errorf("%w: instance %q is partitioned; recovery is not attempted across the partition", ErrRecoveryDenied, assessment.InstanceID))
	case FailureSlow:
		return deny("slow", fmt.Errorf("%w: instance %q is slow, not failed; wait with backoff", ErrRecoveryDenied, assessment.InstanceID))
	default:
		return deny("kind-"+string(assessment.Kind), fmt.Errorf("%w: failure kind %q has no recovery action", ErrRecoveryDenied, assessment.Kind))
	}
	if checkpointID != "" {
		checkpoint, ok := c.checkpoints[checkpointID]
		if !ok {
			return deny("checkpoint-not-found", fmt.Errorf("%w: checkpoint %q", ErrCheckpointNotFound, checkpointID))
		}
		if !checkpoint.ResumeSafe {
			return deny("checkpoint-not-safe", fmt.Errorf("%w: checkpoint %q", ErrCheckpointNotSafe, checkpointID))
		}
	}
	// Kapasitas ledger diperiksa SEBELUM budget dikonsumsi agar
	// kegagalan ledger tidak membakar attempt percobaan ulang.
	if len(c.operations) >= c.maxOperations {
		if !c.evictCompletedLocked() {
			return deny("ledger-full", fmt.Errorf("%w: operation ledger full with in-progress operations", errs.ErrResourceExhausted))
		}
	}
	attempt, err := c.acquireRetryLocked(instanceKey, "re_register", now)
	if err != nil {
		return deny("retry-budget-exhausted", err)
	}
	permit := RecoveryPermit{
		OperationID: operationID,
		ClusterID:   assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
		Operation: "re_register", Attempt: attempt,
		IdempotencyKey: fmt.Sprintf("%s/%s/%d", instanceKey, operationID, attempt),
		Backoff:        exponentialBackoff(c.policy.RetryBaseBackoff, c.policy.RetryMaxBackoff, uint32(attempt)),
		CheckpointID:   checkpointID,
	}
	c.operations[operationID] = &operationRecord{
		fingerprint: fingerprint, instanceKey: instanceKey,
		permit: permit, hasPermit: true,
	}
	c.opOrder = append(c.opOrder, operationID)
	c.emit(RecoveryAuditEvent{
		Time: now, Action: "fleet.recovery.begin",
		ClusterID: assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
		Kind: string(assessment.Kind), OperationID: operationID, Outcome: "ok",
	})
	return permit, nil
}

// CompleteRecovery menandai operasi pemulihan selesai dengan digest
// hasil. Duplikat jaringan dari panggilan yang sama kembali tanpa
// efek samping baru; hasil berbeda untuk operationID yang sama adalah
// konflik.
func (c *FailureCoordinator) CompleteRecovery(ctx context.Context, operationID, resultDigest string) (RecoveryPermit, error) {
	if err := checkContext(ctx); err != nil {
		return RecoveryPermit{}, err
	}
	if !validID(operationID) || !validPayloadDigest(resultDigest) {
		return RecoveryPermit{}, fmt.Errorf("%w: invalid operation id or result digest", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	record, ok := c.operations[operationID]
	if !ok {
		return RecoveryPermit{}, fmt.Errorf("%w: operation %q", ErrOperationNotFound, operationID)
	}
	_, err := c.completeOperationLocked(operationID, resultDigest)
	if err != nil {
		return RecoveryPermit{}, err
	}
	permit := record.permit
	permit.Completed = true
	if !record.hasPermit {
		// Operasi generik: turunkan identitas audit dari instanceKey
		// (ID fleet tidak mengandung '/') agar event tetap terisi.
		clusterID, groupID, instanceID := "", "", ""
		if parts := strings.Split(record.instanceKey, "/"); len(parts) == 3 {
			clusterID, groupID, instanceID = parts[0], parts[1], parts[2]
		}
		permit = RecoveryPermit{
			OperationID: operationID, Completed: true,
			ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
		}
	}
	c.emit(RecoveryAuditEvent{
		Time: c.now(), Action: "fleet.recovery.complete",
		ClusterID: permit.ClusterID, GroupID: permit.GroupID, InstanceID: permit.InstanceID,
		OperationID: operationID, Outcome: "ok",
	})
	return permit, nil
}

// CheckpointKind adalah jenis isi checkpoint pemulihan.
type CheckpointKind string

const (
	CheckpointSessionState   CheckpointKind = "session_state"
	CheckpointWorkflowState  CheckpointKind = "workflow_state"
	CheckpointModelResidency CheckpointKind = "model_residency"
)

// Validate memeriksa checkpoint kind adalah nilai tertutup.
func (k CheckpointKind) Validate() error {
	switch k {
	case CheckpointSessionState, CheckpointWorkflowState, CheckpointModelResidency:
		return nil
	default:
		return fmt.Errorf("%w: unknown checkpoint kind %q", errs.ErrInvalidArgument, k)
	}
}

// RecoveryCheckpoint adalah titik pemulihan yang dicatat instance.
// ResumeSafe dihitung fleet saat pencatatan (Persisted && tanpa sesi
// aktif) dan mengabaikan nilai input: checkpoint yang diambil
// di tengah sesi yang masih hidup tidak aman dipakai resume karena
// efeknya dapat terduplikasi. Nilai ResumeSafe pada input tidak
// pernah dipercaya.
type RecoveryCheckpoint struct {
	SchemaVersion  int            `json:"schema_version"`
	CheckpointID   string         `json:"checkpoint_id"`
	ClusterID      string         `json:"cluster_id"`
	GroupID        string         `json:"group_id"`
	InstanceID     string         `json:"instance_id"`
	Kind           CheckpointKind `json:"kind"`
	Generation     uint64         `json:"generation"`
	Revision       Revision       `json:"revision"`
	CreatedAt      time.Time      `json:"created_at"`
	ActiveSessions int            `json:"active_sessions"`
	// Persisted menyatakan snapshot telah tertulis atomik oleh
	// lapisan bawah (dikonfirmasi pemanggil melalui field ini).
	Persisted  bool `json:"persisted"`
	ResumeSafe bool `json:"resume_safe"`
}

// RecordCheckpoint menyimpan satu checkpoint. CheckpointID yang sama
// dengan isi sama bersifat idempoten; isi berbeda adalah konflik.
func (c *FailureCoordinator) RecordCheckpoint(ctx context.Context, checkpoint RecoveryCheckpoint) (RecoveryCheckpoint, error) {
	if err := checkContext(ctx); err != nil {
		return RecoveryCheckpoint{}, err
	}
	if checkpoint.SchemaVersion != SchemaVersion {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: unsupported checkpoint schema version %d", errs.ErrUnsupportedSerializationVersion, checkpoint.SchemaVersion)
	}
	if !validID(checkpoint.CheckpointID) || !validID(checkpoint.ClusterID) || !validID(checkpoint.GroupID) || !validID(checkpoint.InstanceID) {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: invalid checkpoint, cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	if err := checkpoint.Kind.Validate(); err != nil {
		return RecoveryCheckpoint{}, err
	}
	if checkpoint.Generation == 0 {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: checkpoint generation must be positive", errs.ErrInvalidArgument)
	}
	if err := checkpoint.Revision.Validate(); err != nil {
		return RecoveryCheckpoint{}, err
	}
	if checkpoint.ActiveSessions < 0 {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: active sessions must be non-negative", errs.ErrInvalidArgument)
	}
	stored := checkpoint
	stored.Revision = checkpoint.Revision.normalized()
	stored.ResumeSafe = checkpoint.Persisted && checkpoint.ActiveSessions == 0

	c.mu.Lock()
	defer c.mu.Unlock()
	if existing, ok := c.checkpoints[stored.CheckpointID]; ok {
		if !checkpointEqual(existing, &stored) {
			return RecoveryCheckpoint{}, fmt.Errorf("%w: checkpoint %q reused with different content", ErrCheckpointConflict, stored.CheckpointID)
		}
		return cloneCheckpoint(existing), nil
	}
	record := stored
	c.checkpoints[stored.CheckpointID] = &record
	instanceKey := enrollmentKey(stored.ClusterID, stored.GroupID, stored.InstanceID)
	if stored.ResumeSafe {
		if currentID, ok := c.latestSafe[instanceKey]; !ok ||
			c.checkpoints[currentID] == nil || stored.Generation >= c.checkpoints[currentID].Generation {
			c.latestSafe[instanceKey] = stored.CheckpointID
		}
	}
	reason := "unsafe"
	if stored.ResumeSafe {
		reason = "safe"
	}
	c.emit(RecoveryAuditEvent{
		Time: c.now(), Action: "fleet.checkpoint.record",
		ClusterID: stored.ClusterID, GroupID: stored.GroupID, InstanceID: stored.InstanceID,
		Kind: string(stored.Kind), Outcome: "ok", Reason: reason,
	})
	return cloneCheckpoint(&record), nil
}

func checkpointEqual(a, b *RecoveryCheckpoint) bool {
	return a.CheckpointID == b.CheckpointID && a.ClusterID == b.ClusterID && a.GroupID == b.GroupID &&
		a.InstanceID == b.InstanceID && a.Kind == b.Kind && a.Generation == b.Generation &&
		a.Revision.Equal(b.Revision) && a.CreatedAt.Equal(b.CreatedAt) &&
		a.ActiveSessions == b.ActiveSessions && a.Persisted == b.Persisted
}

func cloneCheckpoint(checkpoint *RecoveryCheckpoint) RecoveryCheckpoint {
	out := *checkpoint
	out.Revision = cloneRevision(checkpoint.Revision)
	return out
}

// LatestSafeCheckpoint mengembalikan checkpoint resume-safe terbaru
// satu instance menurut generation.
func (c *FailureCoordinator) LatestSafeCheckpoint(clusterID, groupID, instanceID string) (RecoveryCheckpoint, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	id, ok := c.latestSafe[enrollmentKey(clusterID, groupID, instanceID)]
	if !ok {
		return RecoveryCheckpoint{}, false
	}
	checkpoint, ok := c.checkpoints[id]
	if !ok || !checkpoint.ResumeSafe {
		return RecoveryCheckpoint{}, false
	}
	return cloneCheckpoint(checkpoint), true
}

// ResumeCheckpoint mengembalikan checkpoint untuk dipakai resume.
// Checkpoint yang tidak ada atau tidak resume-safe ditolak eksplisit.
// Pemanggil wajib memasangkan resume dengan BeginOperation memakai
// operationID yang sama agar retry jaringan tidak mengeksekusi ulang.
func (c *FailureCoordinator) ResumeCheckpoint(ctx context.Context, checkpointID string) (RecoveryCheckpoint, error) {
	if err := checkContext(ctx); err != nil {
		return RecoveryCheckpoint{}, err
	}
	if !validID(checkpointID) {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: invalid checkpoint id %q", errs.ErrInvalidArgument, checkpointID)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	checkpoint, ok := c.checkpoints[checkpointID]
	if !ok {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: checkpoint %q", ErrCheckpointNotFound, checkpointID)
	}
	if !checkpoint.ResumeSafe {
		return RecoveryCheckpoint{}, fmt.Errorf("%w: checkpoint %q has %d active sessions or is not persisted", ErrCheckpointNotSafe, checkpointID, checkpoint.ActiveSessions)
	}
	return cloneCheckpoint(checkpoint), nil
}
