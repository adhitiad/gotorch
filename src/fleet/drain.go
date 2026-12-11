package fleet

import (
	"context"
	"fmt"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SessionLoad adalah beban sesi pada satu instance menurut laporan
// lapisan bawah: sesi aktif biasa dan sesi streaming terpisah, karena
// streaming yang menggantung adalah kasus drain yang paling umum.
type SessionLoad struct {
	Active    int `json:"active"`
	Streaming int `json:"streaming"`
}

func (l SessionLoad) total() int { return l.Active + l.Streaming }

func (l SessionLoad) validate() error {
	if l.Active < 0 || l.Streaming < 0 {
		return fmt.Errorf("%w: session load must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// DrainState adalah posisi satu episode drain.
type DrainState string

const (
	DrainStateDraining        DrainState = "draining"
	DrainStateCompleted       DrainState = "completed"
	DrainStateTimedOutFailed  DrainState = "timed_out_failed"
	DrainStateTimedOutAborted DrainState = "timed_out_aborted"
)

// Validate memeriksa drain state adalah nilai tertutup.
func (s DrainState) Validate() error {
	switch s {
	case DrainStateDraining, DrainStateCompleted, DrainStateTimedOutFailed, DrainStateTimedOutAborted:
		return nil
	default:
		return fmt.Errorf("%w: unknown drain state %q", errs.ErrInvalidArgument, s)
	}
}

// DrainRecord adalah catatan satu episode drain. Hitungan sesi adalah
// laporan lapisan bawah; fleet tidak pernah melihat isi sesi.
// TerminatedSessions terisi hanya pada kegagalan timeout fail-remaining
// dan selalu disertai audit — tidak ada sesi yang hilang tanpa catatan.
// SessionsCleaned mengonfirmasi beban nol sesudah terminasi paksa dan
// merupakan syarat gerbang pelepasan resource bersama completed.
type DrainRecord struct {
	SchemaVersion      int        `json:"schema_version"`
	ClusterID          string     `json:"cluster_id"`
	GroupID            string     `json:"group_id"`
	InstanceID         string     `json:"instance_id"`
	State              DrainState `json:"state"`
	StartedAt          time.Time  `json:"started_at"`
	Deadline           time.Time  `json:"deadline"`
	InitialSessions    int        `json:"initial_sessions"`
	InitialStreaming   int        `json:"initial_streaming"`
	CurrentSessions    int        `json:"current_sessions"`
	CurrentStreaming   int        `json:"current_streaming"`
	TerminatedSessions int        `json:"terminated_sessions,omitempty"`
	SessionsCleaned    bool       `json:"sessions_cleaned,omitempty"`
	CompletedAt        time.Time  `json:"completed_at,omitempty"`
}

// ResourceReleaseRecord mencatat pelepasan referensi model dan
// KV-cache satu instance sesudah cleanup sesi terkonfirmasi. Fleet
// mencatat keputusan dan ukurannya; pemutus referensi fisik (unload
// model, reset KV cache) dilakukan lapisan runtime pemanggil begitu
// gerbang ini lolos.
type ResourceReleaseRecord struct {
	ClusterID     string     `json:"cluster_id"`
	GroupID       string     `json:"group_id"`
	InstanceID    string     `json:"instance_id"`
	Models        []ModelRef `json:"models,omitempty"`
	KVBytes       int64      `json:"kv_bytes"`
	ReleasedAt    time.Time  `json:"released_at"`
	ViaDrainState DrainState `json:"via_drain_state"`
}

func cloneDrain(record *DrainRecord) DrainRecord {
	return *record
}

// StartDrain memulai episode drain satu instance pada beban yang
// dilaporkan. Ini adalah titik berhenti admission: pemanggil wajib
// mengeluarkan instance dari placement (ReadinessSnapshot.Draining)
// mulai dari panggilan ini, sebelum sesi mana pun dikuras. Beban nol
// pada start menyelesaikan drain seketika.
func (c *RolloutCoordinator) StartDrain(ctx context.Context, clusterID, groupID, instanceID string, load SessionLoad) (DrainRecord, error) {
	if err := checkContext(ctx); err != nil {
		return DrainRecord{}, err
	}
	if !validID(clusterID) || !validID(groupID) || !validID(instanceID) {
		return DrainRecord{}, fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	if err := load.validate(); err != nil {
		return DrainRecord{}, err
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	key := enrollmentKey(clusterID, groupID, instanceID)
	if existing, ok := c.drains[key]; ok && existing.State == DrainStateDraining {
		return DrainRecord{}, fmt.Errorf("%w: instance %q", ErrDrainAlreadyActive, instanceID)
	}
	return cloneDrain(c.startDrainLocked(clusterID, groupID, instanceID, load, now)), nil
}

// startDrainLocked mencatat episode drain baru. Pemanggil memegang
// c.mu dan telah memeriksa tidak ada drain aktif untuk instance itu.
func (c *RolloutCoordinator) startDrainLocked(clusterID, groupID, instanceID string, load SessionLoad, now time.Time) *DrainRecord {
	key := enrollmentKey(clusterID, groupID, instanceID)
	record := &DrainRecord{
		SchemaVersion: SchemaVersion,
		ClusterID:     clusterID, GroupID: groupID, InstanceID: instanceID,
		State: DrainStateDraining, StartedAt: now,
		Deadline:        now.Add(c.policy.DrainTimeout),
		InitialSessions: load.Active, InitialStreaming: load.Streaming,
		CurrentSessions: load.Active, CurrentStreaming: load.Streaming,
	}
	c.drains[key] = record
	// Episode baru menginvalidasi record release episode sebelumnya:
	// release lama tidak boleh disajikan untuk episode ini.
	delete(c.releases, key)
	c.emit(RolloutAuditEvent{
		Time: now, Action: "fleet.drain.start",
		ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID, Outcome: "ok",
	})
	if load.total() == 0 {
		record.State = DrainStateCompleted
		record.SessionsCleaned = true
		record.CompletedAt = now
		c.emit(RolloutAuditEvent{
			Time: now, Action: "fleet.drain.complete",
			ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID, Outcome: "ok",
		})
	}
	return record
}

func (c *RolloutCoordinator) applyTimeoutLocked(record *DrainRecord, now time.Time) {
	if c.policy.OnDrainTimeout == DrainTimeoutFailRemaining {
		record.State = DrainStateTimedOutFailed
		record.TerminatedSessions = record.CurrentSessions + record.CurrentStreaming
		record.CompletedAt = now
		c.emit(RolloutAuditEvent{
			Time: now, Action: "fleet.drain.timeout",
			ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
			Outcome: "error", Reason: "drain-timeout-fail-remaining",
		})
		return
	}
	record.State = DrainStateTimedOutAborted
	record.CompletedAt = now
	c.emit(RolloutAuditEvent{
		Time: now, Action: "fleet.drain.timeout",
		ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
		Outcome: "error", Reason: "drain-timeout-aborted",
	})
}

// UpdateDrainLoad mencatat beban sesi terbaru satu drain aktif.
// Beban nol menyelesaikan drain. Beban positif melewati deadline
// menerapkan tindakan timeout policy secara eksplisit. Sesudah
// timeout fail-remaining, laporan beban nol berikutnya menandai
// SessionsCleaned (syarat pelepasan resource).
func (c *RolloutCoordinator) UpdateDrainLoad(ctx context.Context, clusterID, groupID, instanceID string, load SessionLoad) (DrainRecord, error) {
	if err := checkContext(ctx); err != nil {
		return DrainRecord{}, err
	}
	if err := load.validate(); err != nil {
		return DrainRecord{}, err
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	key := enrollmentKey(clusterID, groupID, instanceID)
	record, ok := c.drains[key]
	if !ok {
		return DrainRecord{}, fmt.Errorf("%w: instance %q", ErrDrainNotFound, instanceID)
	}
	switch record.State {
	case DrainStateDraining:
		record.CurrentSessions = load.Active
		record.CurrentStreaming = load.Streaming
		if load.total() == 0 {
			record.State = DrainStateCompleted
			record.SessionsCleaned = true
			record.CompletedAt = now
			c.emit(RolloutAuditEvent{
				Time: now, Action: "fleet.drain.complete",
				ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID, Outcome: "ok",
			})
		} else if now.After(record.Deadline) {
			c.applyTimeoutLocked(record, now)
		}
	case DrainStateTimedOutFailed:
		record.CurrentSessions = load.Active
		record.CurrentStreaming = load.Streaming
		// Flag dibersihkan kembali bila sesi muncul lagi: gate
		// ReleaseResources/retire tidak boleh lolos oleh flag basi.
		record.SessionsCleaned = load.total() == 0
	case DrainStateCompleted:
		if load.total() > 0 {
			return DrainRecord{}, fmt.Errorf("%w: sessions reappeared on drained instance %q", errs.ErrInvalidState, instanceID)
		}
	case DrainStateTimedOutAborted:
		// Episode selesai; instance kembali melayani normal.
	}
	return cloneDrain(record), nil
}

// ExpireDrains menerapkan timeout pada semua drain aktif yang melewati
// deadline menurut jam koordinator, memakai beban terakhir yang
// dilaporkan. Mengembalikan record yang bertransisi kali ini.
func (c *RolloutCoordinator) ExpireDrains(ctx context.Context) ([]DrainRecord, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	expired := make([]DrainRecord, 0)
	for _, record := range c.drains {
		if record.State == DrainStateDraining && now.After(record.Deadline) {
			c.applyTimeoutLocked(record, now)
			expired = append(expired, cloneDrain(record))
		}
	}
	sort.Slice(expired, func(i, j int) bool {
		return expired[i].InstanceID < expired[j].InstanceID
	})
	return expired, nil
}

// Draining melaporkan apakah instance sedang dalam drain aktif.
// Placement wajib memperlakukan true sebagai tidak eligible.
func (c *RolloutCoordinator) Draining(clusterID, groupID, instanceID string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	record, ok := c.drains[enrollmentKey(clusterID, groupID, instanceID)]
	return ok && record.State == DrainStateDraining
}

// Drain mengembalikan salinan record drain satu instance.
func (c *RolloutCoordinator) Drain(clusterID, groupID, instanceID string) (DrainRecord, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	record, ok := c.drains[enrollmentKey(clusterID, groupID, instanceID)]
	if !ok {
		return DrainRecord{}, false
	}
	return cloneDrain(record), true
}

// ReleaseResources melepaskan referensi model dan KV-cache satu
// instance, hanya bila drain-nya selesai bersih: state completed,
// atau timed_out_failed dengan SessionsCleaned terkonfirmasi.
// Selain itu ditolak ErrResourceReleaseBlocked dan tidak ada
// pelepasan yang dicatat. Pelepasan kedua bersifat idempoten.
func (c *RolloutCoordinator) ReleaseResources(ctx context.Context, clusterID, groupID, instanceID string, models []ModelRef, kvBytes int64) (ResourceReleaseRecord, error) {
	if err := checkContext(ctx); err != nil {
		return ResourceReleaseRecord{}, err
	}
	if !validID(clusterID) || !validID(groupID) || !validID(instanceID) {
		return ResourceReleaseRecord{}, fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	if kvBytes < 0 {
		return ResourceReleaseRecord{}, fmt.Errorf("%w: kv bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if len(models) > maxModelRefs {
		return ResourceReleaseRecord{}, fmt.Errorf("%w: model refs %d exceeds limit %d", errs.ErrInvalidArgument, len(models), maxModelRefs)
	}
	seen := make(map[string]struct{}, len(models))
	for _, model := range models {
		if !validID(model.ModelID) || !validRevisionToken(model.Revision) {
			return ResourceReleaseRecord{}, fmt.Errorf("%w: invalid model ref %q@%q", errs.ErrInvalidArgument, model.ModelID, model.Revision)
		}
		if _, dup := seen[model.ModelID]; dup {
			return ResourceReleaseRecord{}, fmt.Errorf("%w: duplicate model id %q", errs.ErrInvalidArgument, model.ModelID)
		}
		seen[model.ModelID] = struct{}{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	key := enrollmentKey(clusterID, groupID, instanceID)
	if existing, ok := c.releases[key]; ok {
		// Replay idempoten hanya untuk payload yang sama persis;
		// payload berbeda bukan release yang tercatat ini.
		sorted := append([]ModelRef(nil), models...)
		sort.Slice(sorted, func(i, j int) bool { return sorted[i].ModelID < sorted[j].ModelID })
		same := existing.KVBytes == kvBytes && len(existing.Models) == len(sorted)
		for i := range sorted {
			if !same || existing.Models[i] != sorted[i] {
				same = false
				break
			}
		}
		if !same {
			return ResourceReleaseRecord{}, fmt.Errorf("%w: instance %q already released with different payload", ErrResourceReleaseBlocked, instanceID)
		}
		return cloneRelease(existing), nil
	}
	record, ok := c.drains[key]
	if !ok {
		return ResourceReleaseRecord{}, fmt.Errorf("%w: instance %q has no drain record", ErrResourceReleaseBlocked, instanceID)
	}
	cleaned := record.State == DrainStateCompleted ||
		(record.State == DrainStateTimedOutFailed && record.SessionsCleaned)
	if !cleaned {
		return ResourceReleaseRecord{}, fmt.Errorf("%w: instance %q drain state %q", ErrResourceReleaseBlocked, instanceID, record.State)
	}
	sortedModels := append([]ModelRef(nil), models...)
	sort.Slice(sortedModels, func(i, j int) bool { return sortedModels[i].ModelID < sortedModels[j].ModelID })
	release := &ResourceReleaseRecord{
		ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
		Models: sortedModels, KVBytes: kvBytes,
		ReleasedAt: c.now(), ViaDrainState: record.State,
	}
	c.releases[key] = release
	c.emit(RolloutAuditEvent{
		Time: release.ReleasedAt, Action: "fleet.resource.release",
		ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID, Outcome: "ok",
	})
	return cloneRelease(release), nil
}

// ReleasedResources mengembalikan record pelepasan satu instance.
func (c *RolloutCoordinator) ReleasedResources(clusterID, groupID, instanceID string) (ResourceReleaseRecord, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	release, ok := c.releases[enrollmentKey(clusterID, groupID, instanceID)]
	if !ok {
		return ResourceReleaseRecord{}, false
	}
	return cloneRelease(release), true
}

func cloneRelease(record *ResourceReleaseRecord) ResourceReleaseRecord {
	out := *record
	out.Models = append([]ModelRef(nil), record.Models...)
	return out
}
