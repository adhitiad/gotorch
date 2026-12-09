package fleet

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Sentinel kegagalan rollout/drain.
var (
	ErrRolloutAlreadyActive   = errors.New("gotorch: fleet rollout already active")
	ErrRolloutNotFound        = errors.New("gotorch: fleet rollout not found")
	ErrDrainAlreadyActive     = errors.New("gotorch: fleet drain already active")
	ErrDrainNotFound          = errors.New("gotorch: fleet drain not found")
	ErrResourceReleaseBlocked = errors.New("gotorch: fleet resource release blocked before session cleanup")
)

// DrainTimeoutAction adalah tindakan eksplisit ketika drain melewati
// deadline dengan sesi tersisa. Tidak ada mode diam-diam: memilih
// perilaku ini adalah bagian dari policy rollout.
type DrainTimeoutAction string

const (
	// DrainTimeoutFailRemaining mengakhiri sesi yang tersisa secara
	// eksplisit sesudah deadline (executor membatalkan sesi-sesi itu;
	// record mencatat jumlahnya dan audit mencatat keputusannya).
	// Resource hanya boleh dilepas sesudah cleanup dikonfirmasi.
	DrainTimeoutFailRemaining DrainTimeoutAction = "fail_remaining"
	// DrainTimeoutAbort membatalkan drain: instance kembali menerima
	// pekerjaan dan rollout untuk instance itu berhenti. Tidak ada
	// sesi yang diakhiri oleh timeout dalam mode ini.
	DrainTimeoutAbort DrainTimeoutAction = "abort_drain"
)

// Validate memeriksa timeout action adalah nilai tertutup.
func (a DrainTimeoutAction) Validate() error {
	switch a {
	case DrainTimeoutFailRemaining, DrainTimeoutAbort:
		return nil
	default:
		return fmt.Errorf("%w: unknown drain timeout action %q", errs.ErrInvalidArgument, a)
	}
}

const (
	maxRolloutDrainTimeout = time.Hour
)

// RolloutPolicy adalah batas rolling update: berapa instance boleh
// dibuat melebihi replicas (surge) dan berapa yang boleh tidak
// tersedia pada satu waktu (unavailable). Keduanya absolut (bukan
// persen) agar perilaku dapat diuji persis. Keduanya nol bersamaan
// ditolak: rollout tanpa surge dan tanpa unavailable tidak dapat
// bergerak.
type RolloutPolicy struct {
	MaxSurge       uint32
	MaxUnavailable uint32
	DrainTimeout   time.Duration
	OnDrainTimeout DrainTimeoutAction
}

// Validate memeriksa policy dalam batas yang diizinkan.
func (p RolloutPolicy) Validate() error {
	if p.MaxSurge > maxReplicasPerGroup {
		return fmt.Errorf("%w: max surge %d exceeds limit %d", errs.ErrInvalidArgument, p.MaxSurge, maxReplicasPerGroup)
	}
	if p.MaxUnavailable > maxReplicasPerGroup {
		return fmt.Errorf("%w: max unavailable %d exceeds limit %d", errs.ErrInvalidArgument, p.MaxUnavailable, maxReplicasPerGroup)
	}
	if p.MaxSurge == 0 && p.MaxUnavailable == 0 {
		return fmt.Errorf("%w: max surge and max unavailable must not both be zero", errs.ErrInvalidArgument)
	}
	if p.DrainTimeout <= 0 || p.DrainTimeout > maxRolloutDrainTimeout {
		return fmt.Errorf("%w: drain timeout %v outside (0,%v]", errs.ErrInvalidArgument, p.DrainTimeout, maxRolloutDrainTimeout)
	}
	if err := p.OnDrainTimeout.Validate(); err != nil {
		return err
	}
	return nil
}

// RolloutAuditEvent adalah satu peristiwa audit rollout/drain/release
// tanpa secret dan tanpa isi sesi (hanya hitungan).
type RolloutAuditEvent struct {
	Time       time.Time `json:"time"`
	Action     string    `json:"action"` // fleet.rollout.start|fleet.rollout.complete|fleet.drain.start|fleet.drain.complete|fleet.drain.timeout|fleet.resource.release
	ClusterID  string    `json:"cluster_id,omitempty"`
	GroupID    string    `json:"group_id,omitempty"`
	InstanceID string    `json:"instance_id,omitempty"`
	Generation uint64    `json:"generation,omitempty"`
	Outcome    string    `json:"outcome"` // ok | denied | error
	Reason     string    `json:"reason,omitempty"`
}

// RolloutAuditSink menerima RolloutAuditEvent.
type RolloutAuditSink func(RolloutAuditEvent)

// RolloutOptions mengontrol RolloutCoordinator.
type RolloutOptions struct {
	// Now adalah jam koordinator (default time.Now).
	Now func() time.Time
	// AuditSink menerima event rollout. Sink tidak boleh memanggil
	// balik koordinator.
	AuditSink RolloutAuditSink
}

// RolloutInstance adalah snapshot satu instance untuk perencanaan
// rollout. Ready adalah eligibility placement (dari CapabilityVerdict
// T23.2) yang dilaporkan pemanggil; koordinator tidak menghitungnya
// ulang dari capability.
type RolloutInstance struct {
	InstanceID     string         `json:"instance_id"`
	Revision       Revision       `json:"revision"`
	Generation     uint64         `json:"generation"`
	Lifecycle      LifecycleState `json:"lifecycle"`
	Ready          bool           `json:"ready"`
	ActiveSessions int            `json:"active_sessions"`
	Streaming      int            `json:"streaming"`
}

// RolloutActionKind adalah jenis aksi langkah rollout.
type RolloutActionKind string

const (
	RolloutActionCreateInstance RolloutActionKind = "create_instance"
	RolloutActionDrainInstance  RolloutActionKind = "drain_instance"
	RolloutActionRetireInstance RolloutActionKind = "retire_instance"
)

// RolloutAction adalah satu aksi langkah yang harus dieksekusi
// pemanggil (executor): membuat instance baru (Count buah, tanpa nama
// sampai enrollment), memulai drain instance, atau mempensiunkan
// instance yang drain-nya selesai.
type RolloutAction struct {
	Kind             RolloutActionKind `json:"kind"`
	ClusterID        string            `json:"cluster_id"`
	GroupID          string            `json:"group_id"`
	InstanceID       string            `json:"instance_id,omitempty"`
	Count            int               `json:"count,omitempty"`
	TargetRevision   Revision          `json:"target_revision"`
	TargetGeneration uint64            `json:"target_generation"`
}

// RolloutStatus adalah tampilan rollout aktif satu grup. State:
// running (masih ada langkah), complete (semua replicas pada target
// dan tidak ada aksi tertunda), blocked (tidak ada aksi yang dapat
// dilakukan dari snapshot saat ini — menunggu instance eksternal
// muncul/siap, bukan kesalahan).
type RolloutStatus struct {
	ClusterID       string   `json:"cluster_id"`
	GroupID         string   `json:"group_id"`
	TargetRevision  Revision `json:"target_revision"`
	Generation      uint64   `json:"generation"`
	DesiredReplicas uint32   `json:"desired_replicas"`
	State           string   `json:"state"` // running | complete | blocked
	AtTarget        int      `json:"at_target"`
	TotalInstances  int      `json:"total_instances"`
}

type rolloutState struct {
	clusterID       string
	groupID         string
	target          Revision
	generation      uint64
	desiredReplicas uint32
	complete        bool
}

// RolloutCoordinator mengoordinasikan rolling update, drain, dan
// pelepasan resource satu grup pada satu waktu per grup, in-process.
//
// Urutan keselamatan yang ditegakkan koordinator:
//  1. Drain SELALU dimulai sebelum instance dipensiunkan: Step hanya
//     mengeluarkan retire_instance untuk instance yang drain-nya
//     selesai (atau gagal-total dengan cleanup terkonfirmasi).
//  2. StartDrain adalah titik berhenti admission: placement wajib
//     mengeluarkan instance dari snapshot sejak drain aktif
//     (ReadinessSnapshot.Draining, gerbang T23.2) — drain tidak pernah
//     dimulai diam-diam setelah sesi anak masuk.
//  3. Deadline drain eksplisit: timeout memilih fail-remaining yang
//     tercatat atau abort yang mengembalikan instance; tidak ada
//     terminasi sesi senyap.
//  4. Resource hanya dilepas sesudah cleanup sesi terkonfirmasi
//     (ReleaseResources menolak selain itu).
//
// Koordinator tidak menjalankan proses, jaringan, atau timer: pemanggil
// mengeksekusi RolloutAction, melaporkan snapshot baru ke Step, dan
// melaporkan beban sesi ke UpdateDrainLoad/ExpireDrains.
type RolloutCoordinator struct {
	mu     sync.Mutex
	policy RolloutPolicy
	now    func() time.Time
	audit  RolloutAuditSink

	rollouts map[string]*rolloutState
	drains   map[string]*DrainRecord
	releases map[string]*ResourceReleaseRecord
}

// NewRolloutCoordinator membuat koordinator dengan policy tervalidasi.
func NewRolloutCoordinator(policy RolloutPolicy, opts RolloutOptions) (*RolloutCoordinator, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &RolloutCoordinator{
		policy: policy, now: now, audit: opts.AuditSink,
		rollouts: make(map[string]*rolloutState),
		drains:   make(map[string]*DrainRecord),
		releases: make(map[string]*ResourceReleaseRecord),
	}, nil
}

func (c *RolloutCoordinator) emit(event RolloutAuditEvent) {
	if c.audit != nil {
		c.audit(event)
	}
}

// Start memulai rollout satu grup menuju revision target pada
// generation desired. Start idempoten untuk target+generation yang
// sama; target berbeda saat rollout aktif ditolak
// ErrRolloutAlreadyActive (selesaikan/rollback dulu lewat deployment).
func (c *RolloutCoordinator) Start(ctx context.Context, clusterID, groupID string, target Revision, generation uint64, desiredReplicas uint32) (RolloutStatus, error) {
	if err := checkContext(ctx); err != nil {
		return RolloutStatus{}, err
	}
	if !validID(clusterID) || !validID(groupID) {
		return RolloutStatus{}, fmt.Errorf("%w: invalid cluster or group id", errs.ErrInvalidArgument)
	}
	if err := target.Validate(); err != nil {
		return RolloutStatus{}, err
	}
	if c.policy.MaxUnavailable > desiredReplicas {
		return RolloutStatus{}, fmt.Errorf("%w: max unavailable %d exceeds desired replicas %d", errs.ErrInvalidArgument, c.policy.MaxUnavailable, desiredReplicas)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	key := deploymentKey(clusterID, groupID)
	if existing, ok := c.rollouts[key]; ok && !existing.complete {
		if existing.generation != generation || !existing.target.Equal(target) {
			return RolloutStatus{}, fmt.Errorf("%w: cluster %q group %q", ErrRolloutAlreadyActive, clusterID, groupID)
		}
		return RolloutStatus{
			ClusterID: clusterID, GroupID: groupID, TargetRevision: cloneRevision(existing.target),
			Generation: existing.generation, DesiredReplicas: existing.desiredReplicas, State: "running",
		}, nil
	}
	state := &rolloutState{
		clusterID: clusterID, groupID: groupID,
		target: target.normalized(), generation: generation, desiredReplicas: desiredReplicas,
	}
	c.rollouts[key] = state
	c.emit(RolloutAuditEvent{
		Time: c.now(), Action: "fleet.rollout.start",
		ClusterID: clusterID, GroupID: groupID, Generation: generation, Outcome: "ok",
	})
	return RolloutStatus{
		ClusterID: clusterID, GroupID: groupID, TargetRevision: cloneRevision(state.target),
		Generation: generation, DesiredReplicas: desiredReplicas, State: "running",
	}, nil
}

// Status mengembalikan status rollout tersimpan satu grup.
func (c *RolloutCoordinator) Status(clusterID, groupID string) (RolloutStatus, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	state, ok := c.rollouts[deploymentKey(clusterID, groupID)]
	if !ok {
		return RolloutStatus{}, false
	}
	view := RolloutStatus{
		ClusterID: state.clusterID, GroupID: state.groupID,
		TargetRevision: cloneRevision(state.target), Generation: state.generation,
		DesiredReplicas: state.desiredReplicas, State: "running",
	}
	if state.complete {
		view.State = "complete"
	}
	return view, true
}
