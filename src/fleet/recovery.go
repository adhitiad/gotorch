package fleet

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Sentinel kegagalan recovery.
var (
	ErrRecoveryDenied        = errors.New("gotorch: fleet recovery denied")
	ErrRetryBudgetExhausted  = errors.New("gotorch: fleet retry budget exhausted")
	ErrOperationConflict     = errors.New("gotorch: fleet operation conflict")
	ErrOperationNotFound     = errors.New("gotorch: fleet operation not found")
	ErrRequalificationDenied = errors.New("gotorch: fleet requalification denied")
	ErrCheckpointNotSafe     = errors.New("gotorch: fleet checkpoint is not resume-safe")
	ErrCheckpointNotFound    = errors.New("gotorch: fleet checkpoint not found")
	ErrCheckpointConflict    = errors.New("gotorch: fleet checkpoint conflict")
)

const (
	maxRecoveryWindow    = 24 * time.Hour
	defaultMaxOperations = 4096
	maxOperationsLimit   = 1 << 20
)

// RecoveryPolicy mengatur ambang eskalasi karantina, rekualifikasi,
// dan budget percobaan ulang.
type RecoveryPolicy struct {
	Failure                    FailurePolicy
	QuarantineAfterConsecutive int
	RequalifyHealthyStreak     int
	RetryMaxAttempts           int
	RetryWindow                time.Duration
	RetryBaseBackoff           time.Duration
	RetryMaxBackoff            time.Duration
	// MaxOperations membatasi ledger operasi idempoten (nol diarahkan
	// konstruktor ke defaultMaxOperations).
	MaxOperations int
}

// Validate memeriksa recovery policy dalam batas.
func (p RecoveryPolicy) Validate() error {
	if err := p.Failure.Validate(); err != nil {
		return err
	}
	if p.QuarantineAfterConsecutive < 1 || p.QuarantineAfterConsecutive > 64 {
		return fmt.Errorf("%w: quarantine after consecutive %d outside [1,64]", errs.ErrInvalidArgument, p.QuarantineAfterConsecutive)
	}
	if p.RequalifyHealthyStreak < 1 || p.RequalifyHealthyStreak > 64 {
		return fmt.Errorf("%w: requalify healthy streak %d outside [1,64]", errs.ErrInvalidArgument, p.RequalifyHealthyStreak)
	}
	if p.RetryMaxAttempts < 1 || p.RetryMaxAttempts > maxReconcileAttempts {
		return fmt.Errorf("%w: retry max attempts %d outside [1,%d]", errs.ErrInvalidArgument, p.RetryMaxAttempts, maxReconcileAttempts)
	}
	if p.RetryWindow <= 0 || p.RetryWindow > maxRecoveryWindow {
		return fmt.Errorf("%w: retry window %v outside (0,%v]", errs.ErrInvalidArgument, p.RetryWindow, maxRecoveryWindow)
	}
	if p.RetryBaseBackoff <= 0 {
		return fmt.Errorf("%w: retry base backoff must be positive", errs.ErrInvalidArgument)
	}
	if p.RetryMaxBackoff < p.RetryBaseBackoff || p.RetryMaxBackoff > maxBackoffLimit {
		return fmt.Errorf("%w: retry max backoff %v outside [base,%v]", errs.ErrInvalidArgument, p.RetryMaxBackoff, maxBackoffLimit)
	}
	if p.MaxOperations < 0 || p.MaxOperations > maxOperationsLimit {
		return fmt.Errorf("%w: max operations %d outside [0,%d]", errs.ErrInvalidArgument, p.MaxOperations, maxOperationsLimit)
	}
	return nil
}

// RecoveryAuditEvent adalah satu peristiwa audit recovery tanpa isi
// sesi atau payload operasi (hanya identitas, operasi, hitungan).
type RecoveryAuditEvent struct {
	Time        time.Time `json:"time"`
	Action      string    `json:"action"` // fleet.failure.record|fleet.quarantine.escalate|fleet.requalify|fleet.recovery.begin|fleet.recovery.complete|fleet.checkpoint.record
	ClusterID   string    `json:"cluster_id,omitempty"`
	GroupID     string    `json:"group_id,omitempty"`
	InstanceID  string    `json:"instance_id,omitempty"`
	Kind        string    `json:"kind,omitempty"`
	OperationID string    `json:"operation_id,omitempty"`
	Outcome     string    `json:"outcome"` // ok | denied | error
	Reason      string    `json:"reason,omitempty"`
}

// RecoveryAuditSink menerima RecoveryAuditEvent.
type RecoveryAuditSink func(RecoveryAuditEvent)

// RecoveryOptions mengontrol FailureCoordinator.
type RecoveryOptions struct {
	Now func() time.Time
	// Ledger adalah ledger karantina bersama (dari CapabilityReconciler
	// bila ada). Nil berarti ledger in-memory baru.
	Ledger *QuarantineLedger
	// AuditSink menerima event recovery. Sink tidak boleh memanggil
	// balik koordinator.
	AuditSink RecoveryAuditSink
}

// FailureRecord adalah ringkasan eskalasi satu instance.
type FailureRecord struct {
	ClusterID   string      `json:"cluster_id"`
	GroupID     string      `json:"group_id"`
	InstanceID  string      `json:"instance_id"`
	Kind        FailureKind `json:"kind"`
	Consecutive int         `json:"consecutive"`
	Quarantined bool        `json:"quarantined"`
	LastAt      time.Time   `json:"last_at"`
}

// OperationPermit adalah hasil BeginOperation: Execute=true hanya
// untuk penelepon pertama; duplikat harus membaca state yang ada dan
// tidak mengeksekusi efek samping lagi.
type OperationPermit struct {
	OperationID  string `json:"operation_id"`
	Duplicate    bool   `json:"duplicate"`
	Completed    bool   `json:"completed"`
	ResultDigest string `json:"result_digest,omitempty"`
}

type operationRecord struct {
	fingerprint  string
	instanceKey  string
	completed    bool
	resultDigest string
	permit       RecoveryPermit
	hasPermit    bool
}

type failureStreak struct {
	kind  FailureKind
	count int
	last  time.Time
}

// FailureCoordinator mengoordinasikan klasifikasi kegagalan,
// eskalasi karantina, rekualifikasi, budget percobaan ulang, ledger
// operasi idempoten, dan checkpoint pemulihan — semuanya in-memory
// per-proses dengan batas eksplisit.
//
// Prinsip yang ditegakkan: transport jaringan diasumsikan
// at-least-once. Ledger operasi mencegah efek samping ganda untuk
// operationID yang sama selama record-nya bertahan (batas
// MaxOperations hanya mengeviksi operasi yang sudah completed), dan
// permit recovery membawa idempotency key yang stabil — keduanya
// mengurangi duplikasi, tidak ada yang mengklaim exactly-once.
type FailureCoordinator struct {
	mu            sync.Mutex
	policy        RecoveryPolicy
	ledger        *QuarantineLedger
	now           func() time.Time
	audit         RecoveryAuditSink
	maxOperations int

	streaks     map[string]failureStreak
	operations  map[string]*operationRecord
	opOrder     []string
	retryTimes  map[string][]time.Time
	checkpoints map[string]*RecoveryCheckpoint
	latestSafe  map[string]string
}

// NewFailureCoordinator membuat koordinator recovery tervalidasi.
func NewFailureCoordinator(policy RecoveryPolicy, opts RecoveryOptions) (*FailureCoordinator, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	ledger := opts.Ledger
	if ledger == nil {
		ledger = NewQuarantineLedger(now)
	}
	maxOps := policy.MaxOperations
	if maxOps == 0 {
		maxOps = defaultMaxOperations
	}
	return &FailureCoordinator{
		policy: policy, ledger: ledger, now: now, audit: opts.AuditSink,
		maxOperations: maxOps,
		streaks:       make(map[string]failureStreak),
		operations:    make(map[string]*operationRecord),
		retryTimes:    make(map[string][]time.Time),
		checkpoints:   make(map[string]*RecoveryCheckpoint),
		latestSafe:    make(map[string]string),
	}, nil
}

// Ledger mengembalikan ledger karantina koordinator.
func (c *FailureCoordinator) Ledger() *QuarantineLedger { return c.ledger }

func (c *FailureCoordinator) emit(event RecoveryAuditEvent) {
	if c.audit != nil {
		c.audit(event)
	}
}

// Classify memetakan observasi menjadi assessment dengan policy
// koordinator dan jam koordinator.
func (c *FailureCoordinator) Classify(observation FailureObservation) (FailureAssessment, error) {
	return ClassifyFailure(observation, c.policy.Failure, c.now())
}

// AssessAndRecord mengklasifikasikan observasi lalu mencatatnya:
// kegagalan menaikkan streak (dan dapat mengeskalasi ke karantina),
// vonis none mereset streak.
func (c *FailureCoordinator) AssessAndRecord(ctx context.Context, observation FailureObservation) (FailureAssessment, FailureRecord, error) {
	if err := checkContext(ctx); err != nil {
		return FailureAssessment{}, FailureRecord{}, err
	}
	assessment, err := c.Classify(observation)
	if err != nil {
		return FailureAssessment{}, FailureRecord{}, err
	}
	record, err := c.RecordAssessment(ctx, assessment)
	if err != nil {
		return FailureAssessment{}, FailureRecord{}, err
	}
	return assessment, record, nil
}

// RecordAssessment mencatat satu assessment. Vonis none mereset
// streak kegagalan instance. Kegagalan berurutan mencapai ambang
// policy mengeskalasi instance ke ledger karantina (sekali per
// episode: verdict sintetis hanya dicatat saat transisi).
func (c *FailureCoordinator) RecordAssessment(ctx context.Context, assessment FailureAssessment) (FailureRecord, error) {
	if err := checkContext(ctx); err != nil {
		return FailureRecord{}, err
	}
	if err := assessment.Kind.Validate(); err != nil {
		return FailureRecord{}, err
	}
	if !validID(assessment.ClusterID) || !validID(assessment.GroupID) || !validID(assessment.InstanceID) {
		return FailureRecord{}, fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	key := enrollmentKey(assessment.ClusterID, assessment.GroupID, assessment.InstanceID)
	base := FailureRecord{
		ClusterID: assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
		Kind: assessment.Kind, LastAt: assessment.AssessedAt,
	}
	if assessment.Kind == FailureNone {
		delete(c.streaks, key)
		base.Quarantined = c.ledger.Active(assessment.ClusterID, assessment.GroupID, assessment.InstanceID)
		return base, nil
	}
	streak := c.streaks[key]
	if streak.kind == assessment.Kind {
		streak.count++
	} else {
		streak = failureStreak{kind: assessment.Kind, count: 1}
	}
	streak.last = assessment.AssessedAt
	c.streaks[key] = streak
	base.Consecutive = streak.count
	base.Quarantined = c.ledger.Active(assessment.ClusterID, assessment.GroupID, assessment.InstanceID)
	if streak.count >= c.policy.QuarantineAfterConsecutive && !base.Quarantined {
		verdict := CapabilityVerdict{
			SchemaVersion: SchemaVersion,
			ClusterID:     assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
			ModelID: assessment.ModelID, ModelRevision: assessment.ModelRevision,
			Status: StatusIncompatible, Quarantine: true,
			Reasons:     []string{"failure:" + string(assessment.Kind)},
			EvaluatedAt: assessment.AssessedAt,
		}
		c.ledger.RecordVerdict(verdict)
		base.Quarantined = true
		c.emit(RecoveryAuditEvent{
			Time: c.now(), Action: "fleet.quarantine.escalate",
			ClusterID: assessment.ClusterID, GroupID: assessment.GroupID, InstanceID: assessment.InstanceID,
			Kind: string(assessment.Kind), Outcome: "error", Reason: "consecutive-failure-threshold",
		})
	}
	return base, nil
}

// RecordHealthy mereset streak kegagalan satu instance setelah
// pemeriksaan sehat yang eksplisit dari pemanggil.
func (c *FailureCoordinator) RecordHealthy(ctx context.Context, clusterID, groupID, instanceID string, at time.Time) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if !validID(clusterID) || !validID(groupID) || !validID(instanceID) {
		return fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.streaks, enrollmentKey(clusterID, groupID, instanceID))
	return nil
}

// RequalificationRequest meminta pencabutan karantina satu instance.
type RequalificationRequest struct {
	ClusterID  string
	GroupID    string
	InstanceID string
	// HealthyStreak adalah jumlah pemeriksaan sehat berurutan
	// menurut ledger pemanggil untuk jalur policy-driven.
	HealthyStreak int
	// LatestKind adalah vonis terakhir; jalur policy mensyaratkan none.
	LatestKind FailureKind
	// LatestAssessedAt adalah waktu vonis terakhir; jalur policy
	// mensyaratkan masih segar menurut HeartbeatTimeout.
	LatestAssessedAt time.Time
	// OperatorApproved memilih jalur eksplisit operator (Clear
	// langsung setelah pemeriksaan manusia/sistem luar).
	OperatorApproved bool
}

// Requalify mencabut karantina instance lewat salah satu dari dua
// jalur eksplisit: persetujuan operator, atau policy-driven (streak
// sehat mencapai ambang DAN vonis terakhir sehat yang masih segar).
// Jalur policy yang tidak memenuhi syarat ditolak
// ErrRequalificationDenied — karantina tidak pernah bersih diam-diam.
func (c *FailureCoordinator) Requalify(ctx context.Context, request RequalificationRequest) (QuarantineRecord, error) {
	if err := checkContext(ctx); err != nil {
		return QuarantineRecord{}, err
	}
	if !validID(request.ClusterID) || !validID(request.GroupID) || !validID(request.InstanceID) {
		return QuarantineRecord{}, fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	clusterID, groupID, instanceID := request.ClusterID, request.GroupID, request.InstanceID
	if !c.ledger.Active(clusterID, groupID, instanceID) {
		record, ok := c.ledger.Record(clusterID, groupID, instanceID)
		if !ok {
			return QuarantineRecord{}, fmt.Errorf("%w: instance %q", ErrQuarantineNotFound, instanceID)
		}
		return record, nil
	}
	deny := func(reason string) (QuarantineRecord, error) {
		c.emit(RecoveryAuditEvent{
			Time: now, Action: "fleet.requalify",
			ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
			Outcome: "denied", Reason: reason,
		})
		return QuarantineRecord{}, fmt.Errorf("%w: instance %q (%s)", ErrRequalificationDenied, instanceID, reason)
	}
	if request.OperatorApproved {
		record, err := c.ledger.Clear(clusterID, groupID, instanceID)
		if err != nil {
			return QuarantineRecord{}, err
		}
		delete(c.streaks, enrollmentKey(clusterID, groupID, instanceID))
		c.emit(RecoveryAuditEvent{
			Time: now, Action: "fleet.requalify",
			ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
			Outcome: "ok", Reason: "operator-approved",
		})
		return record, nil
	}
	if request.LatestKind != FailureNone {
		return deny("latest-not-healthy")
	}
	if request.HealthyStreak < c.policy.RequalifyHealthyStreak {
		return deny("streak-insufficient")
	}
	if request.LatestAssessedAt.IsZero() || now.Sub(request.LatestAssessedAt) > c.policy.Failure.HeartbeatTimeout ||
		request.LatestAssessedAt.After(now.Add(maxClockSkew)) {
		return deny("latest-stale")
	}
	record, err := c.ledger.Clear(clusterID, groupID, instanceID)
	if err != nil {
		return QuarantineRecord{}, err
	}
	delete(c.streaks, enrollmentKey(clusterID, groupID, instanceID))
	c.emit(RecoveryAuditEvent{
		Time: now, Action: "fleet.requalify",
		ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
		Outcome: "ok", Reason: "policy-driven",
	})
	return record, nil
}
