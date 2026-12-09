package fleet

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// FailureKind adalah klasifikasi kegagalan satu instance dari satu
// observasi. Klasifikasi adalah keputusan control plane dari bukti
// yang dilaporkan lapisan bawah; ia tidak pernah menyimpulkan lebih
// dari buktinya (khususnya, kesunyian remote tidak otomatis berarti
// crash — itu bisa partition, dan assessment mengatakannya).
type FailureKind string

const (
	FailureNone           FailureKind = "none"
	FailureCrash          FailureKind = "crash"
	FailureSlow           FailureKind = "slow"
	FailurePartition      FailureKind = "partition"
	FailureUnhealthyModel FailureKind = "unhealthy_model"
	FailureIndeterminate  FailureKind = "indeterminate"
)

// Validate memeriksa failure kind adalah nilai tertutup.
func (k FailureKind) Validate() error {
	switch k {
	case FailureNone, FailureCrash, FailureSlow, FailurePartition, FailureUnhealthyModel, FailureIndeterminate:
		return nil
	default:
		return fmt.Errorf("%w: unknown failure kind %q", errs.ErrInvalidArgument, k)
	}
}

// RecommendedAction adalah tindakan yang direkomendasikan assessment.
type RecommendedAction string

const (
	ActionNone       RecommendedAction = "none"
	ActionWait       RecommendedAction = "wait"
	ActionReRegister RecommendedAction = "re_register"
	ActionIsolate    RecommendedAction = "isolate"
	ActionQuarantine RecommendedAction = "quarantine"
)

// Validate memeriksa recommended action adalah nilai tertutup.
func (a RecommendedAction) Validate() error {
	switch a {
	case ActionNone, ActionWait, ActionReRegister, ActionIsolate, ActionQuarantine:
		return nil
	default:
		return fmt.Errorf("%w: unknown recommended action %q", errs.ErrInvalidArgument, a)
	}
}

// Kode bukti assessment. Himpunan tertutup untuk otomasi dan audit.
const (
	EvidenceProcessDead    = "process-dead"
	EvidenceProcessUnknown = "process-unknown"
	EvidenceHeartbeatStale = "heartbeat-stale"
	EvidenceHeartbeatFresh = "heartbeat-fresh"
	EvidenceUnreachable    = "unreachable"
	EvidenceReachable      = "reachable"
	EvidenceSlowLatency    = "slow-latency"
	EvidenceModelUnloaded  = "model-unloaded"
	EvidenceModelNotReady  = "model-not-ready"
	EvidenceWorkerNotReady = "worker-not-ready"
	EvidenceDraining       = "draining"
)

// FailurePolicy adalah ambang klasifikasi kegagalan.
type FailurePolicy struct {
	// HeartbeatTimeout adalah umur heartbeat maksimum sebelum
	// kesunyian dianggap bukti kegagalan.
	HeartbeatTimeout time.Duration
	// SlowLatencyThreshold adalah latensi respons (sampel terakhir
	// yang dilaporkan observer) yang melampaui ini dicurigai lambat.
	SlowLatencyThreshold time.Duration
	// MinSlowSamples adalah jumlah sampel lambat berurutan minimum
	// sebelum vonis slow (melindungi dari lonjakan tunggal).
	MinSlowSamples int
}

const (
	maxFailureHeartbeatTimeout = time.Hour
	maxFailureSlowSamples      = 16
)

// Validate memeriksa failure policy dalam batas.
func (p FailurePolicy) Validate() error {
	if p.HeartbeatTimeout <= 0 || p.HeartbeatTimeout > maxFailureHeartbeatTimeout {
		return fmt.Errorf("%w: heartbeat timeout %v outside (0,%v]", errs.ErrInvalidArgument, p.HeartbeatTimeout, maxFailureHeartbeatTimeout)
	}
	if p.SlowLatencyThreshold <= 0 || p.SlowLatencyThreshold > maxFailureHeartbeatTimeout {
		return fmt.Errorf("%w: slow latency threshold %v outside (0,%v]", errs.ErrInvalidArgument, p.SlowLatencyThreshold, maxFailureHeartbeatTimeout)
	}
	if p.MinSlowSamples < 1 || p.MinSlowSamples > maxFailureSlowSamples {
		return fmt.Errorf("%w: min slow samples %d outside [1,%d]", errs.ErrInvalidArgument, p.MinSlowSamples, maxFailureSlowSamples)
	}
	return nil
}

// DefaultFailurePolicy mengembalikan ambang awal yang wajar.
func DefaultFailurePolicy() FailurePolicy {
	return FailurePolicy{
		HeartbeatTimeout:     30 * time.Second,
		SlowLatencyThreshold: 5 * time.Second,
		MinSlowSamples:       3,
	}
}

// FailureObservation adalah bukti satu instance pada satu saat:
// dimensi readiness (T23.2), keterjangkauan proses, umur heartbeat
// terakhir, latensi respons terakhir, dan jumlah sampel lambat
// berurutan menurut observer (supervisor/runtime).
type FailureObservation struct {
	SchemaVersion    int                 `json:"schema_version"`
	ClusterID        string              `json:"cluster_id"`
	GroupID          string              `json:"group_id"`
	InstanceID       string              `json:"instance_id"`
	Process          ProcessState        `json:"process"`
	ProcessReachable bool                `json:"process_reachable"`
	Worker           WorkerReadiness     `json:"worker"`
	ModelID          string              `json:"model_id"`
	ModelRevision    string              `json:"model_revision"`
	ModelState       ModelReadinessState `json:"model_state"`
	Draining         bool                `json:"draining"`
	LastHeartbeatAt  time.Time           `json:"last_heartbeat_at,omitempty"`
	ResponseLatency  time.Duration       `json:"response_latency_ns"`
	SlowSamples      int                 `json:"slow_samples"`
	ObservedAt       time.Time           `json:"observed_at"`
}

// Validate memeriksa invarian observasi.
func (o FailureObservation) Validate() error {
	if o.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported failure schema version %d", errs.ErrUnsupportedSerializationVersion, o.SchemaVersion)
	}
	if !validID(o.ClusterID) || !validID(o.GroupID) || !validID(o.InstanceID) {
		return fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	if err := o.Process.Validate(); err != nil {
		return err
	}
	if err := o.Worker.Validate(); err != nil {
		return err
	}
	if !validID(o.ModelID) {
		return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, o.ModelID)
	}
	if !validRevisionToken(o.ModelRevision) {
		return fmt.Errorf("%w: invalid model revision %q", errs.ErrInvalidArgument, o.ModelRevision)
	}
	if err := o.ModelState.Validate(); err != nil {
		return err
	}
	if o.ResponseLatency < 0 {
		return fmt.Errorf("%w: response latency must be non-negative", errs.ErrInvalidArgument)
	}
	if o.SlowSamples < 0 {
		return fmt.Errorf("%w: slow samples must be non-negative", errs.ErrInvalidArgument)
	}
	if o.ObservedAt.IsZero() {
		return fmt.Errorf("%w: observed_at must be set", errs.ErrInvalidArgument)
	}
	return nil
}

// FailureAssessment adalah vonis classifier untuk satu observasi.
type FailureAssessment struct {
	SchemaVersion  int               `json:"schema_version"`
	ClusterID      string            `json:"cluster_id"`
	GroupID        string            `json:"group_id"`
	InstanceID     string            `json:"instance_id"`
	ModelID        string            `json:"model_id"`
	ModelRevision  string            `json:"model_revision"`
	Kind           FailureKind       `json:"kind"`
	Action         RecommendedAction `json:"action"`
	Evidence       []string          `json:"evidence"`
	AssessedAt     time.Time         `json:"assessed_at"`
	HeartbeatKnown bool              `json:"heartbeat_known"`
	HeartbeatAge   time.Duration     `json:"heartbeat_age_ns"`
}

// ClassifyFailure memetakan satu observasi menjadi vonis deterministik.
// Urutan pemeriksaan disengaja: crash eksplisit dari supervisor
// mengalahkan semua; drain yang disengaja bukan kegagalan; model
// unloaded pada proses alive yang ready adalah unhealthy_model;
// kesunyian heartbeat adalah partition (bukan crash) kecuali proses
// memang dilaporkan mati. Assessment tidak pernah mengklaim
// exactly-once atau sebab yang tidak ada di bukti.
func ClassifyFailure(observation FailureObservation, policy FailurePolicy, now time.Time) (FailureAssessment, error) {
	if err := policy.Validate(); err != nil {
		return FailureAssessment{}, err
	}
	if err := observation.Validate(); err != nil {
		return FailureAssessment{}, err
	}
	if now.IsZero() {
		return FailureAssessment{}, fmt.Errorf("%w: assessment time must be set", errs.ErrInvalidArgument)
	}
	assessment := FailureAssessment{
		SchemaVersion: SchemaVersion,
		ClusterID:     observation.ClusterID, GroupID: observation.GroupID, InstanceID: observation.InstanceID,
		ModelID: observation.ModelID, ModelRevision: observation.ModelRevision,
		AssessedAt: now,
	}
	heartbeatKnown := !observation.LastHeartbeatAt.IsZero()
	assessment.HeartbeatKnown = heartbeatKnown
	stale := !heartbeatKnown
	if heartbeatKnown {
		assessment.HeartbeatAge = now.Sub(observation.LastHeartbeatAt)
		stale = assessment.HeartbeatAge < 0 || assessment.HeartbeatAge > policy.HeartbeatTimeout
	}
	finish := func(kind FailureKind, action RecommendedAction, evidence ...string) (FailureAssessment, error) {
		assessment.Kind = kind
		assessment.Action = action
		assessment.Evidence = evidence
		return assessment, nil
	}

	if observation.Process == ProcessDead {
		evidence := []string{EvidenceProcessDead}
		if !observation.ProcessReachable {
			evidence = append(evidence, EvidenceUnreachable)
		}
		return finish(FailureCrash, ActionReRegister, evidence...)
	}
	if observation.Draining {
		return finish(FailureNone, ActionNone, EvidenceDraining)
	}
	if observation.Process == ProcessAlive && observation.Worker == ReadinessReady &&
		observation.ModelState == ModelReadinessUnloaded {
		return finish(FailureUnhealthyModel, ActionQuarantine, EvidenceModelUnloaded)
	}
	if stale {
		if !observation.ProcessReachable || observation.Process == ProcessUnknown {
			return finish(FailurePartition, ActionIsolate, EvidenceHeartbeatStale, EvidenceUnreachable)
		}
		return finish(FailureIndeterminate, ActionWait, EvidenceHeartbeatStale, EvidenceReachable)
	}
	// Heartbeat segar dari sini.
	if observation.Process == ProcessUnknown {
		return finish(FailureIndeterminate, ActionWait, EvidenceProcessUnknown, EvidenceHeartbeatFresh)
	}
	if observation.ResponseLatency > policy.SlowLatencyThreshold {
		if observation.SlowSamples >= policy.MinSlowSamples {
			return finish(FailureSlow, ActionWait, EvidenceHeartbeatFresh, EvidenceSlowLatency)
		}
		return finish(FailureIndeterminate, ActionWait, EvidenceHeartbeatFresh, EvidenceSlowLatency)
	}
	if observation.Process == ProcessAlive && observation.Worker == ReadinessReady &&
		observation.ModelState == ModelReadinessReady {
		return finish(FailureNone, ActionNone, EvidenceHeartbeatFresh, EvidenceReachable)
	}
	evidence := []string{EvidenceHeartbeatFresh}
	if observation.Worker != ReadinessReady {
		evidence = append(evidence, EvidenceWorkerNotReady)
	}
	if observation.ModelState != ModelReadinessReady {
		evidence = append(evidence, EvidenceModelNotReady)
	}
	return finish(FailureIndeterminate, ActionWait, evidence...)
}
