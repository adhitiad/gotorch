// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// WorkerStatus adalah status siklus hidup worker.
type WorkerStatus uint8

const (
	// WorkerStatusUnregistered adalah status awal sebelum registrasi.
	WorkerStatusUnregistered WorkerStatus = iota
	// WorkerStatusRegistering berarti worker sedang mendaftarkan diri.
	WorkerStatusRegistering
	// WorkerStatusRegistered berarti worker terdaftar dan siap.
	WorkerStatusRegistered
	// WorkerStatusActive berarti worker aktif dalam world.
	WorkerStatusActive
	// WorkerStatusLeaving berarti worker sedang meninggalkan world.
	WorkerStatusLeaving
	// WorkerStatusLeft berarti worker telah meninggalkan world.
	WorkerStatusLeft
	// WorkerStatusFailed berarti worker gagal (crash/timeout).
	WorkerStatusFailed
)

// String mengembalikan nama kanonik status worker.
func (s WorkerStatus) String() string {
	switch s {
	case WorkerStatusUnregistered:
		return "unregistered"
	case WorkerStatusRegistering:
		return "registering"
	case WorkerStatusRegistered:
		return "registered"
	case WorkerStatusActive:
		return "active"
	case WorkerStatusLeaving:
		return "leaving"
	case WorkerStatusLeft:
		return "left"
	case WorkerStatusFailed:
		return "failed"
	default:
		return fmt.Sprintf("worker_status(%d)", s)
	}
}

// Heartbeat adalah catatan detak jadi satu worker.
type Heartbeat struct {
	WorkerID    WorkerID
	Rank        uint32
	Epoch       uint64
	Timestamp   time.Time
	Sequence    uint64
	ResourceUse ResourceUse
}

// ResourceUse mencakup penggunaan sumber daya worker saat heartbeat.
type ResourceUse struct {
	CPUPercent    float64
	MemUsedBytes  int64
	MemTotalBytes int64
}

// WorkerManager mengelola registrasi, heartbeat, dan perubahan membership worker.
type WorkerManager struct {
	mu      sync.RWMutex
	limits  ResourceLimits
	members map[WorkerID]*Member
	byRank  map[uint32]*Member
	worldID WorldID
	nextSeq uint64
	version uint64
	metrics *Metrics
	logger  Logger
}

// NewWorkerManager membuat WorkerManager baru.
func NewWorkerManager(worldID WorldID, limits ResourceLimits) *WorkerManager {
	return &WorkerManager{
		limits:  limits,
		members: make(map[WorkerID]*Member),
		byRank:  make(map[uint32]*Member),
		worldID: worldID,
		version: 0,
		metrics: &Metrics{},
		logger:  NopLogger{},
	}
}

// SetObserver mengatur logger dan metrics opsional. Nilai nil diabaikan.
func (w *WorkerManager) SetObserver(logger Logger, metrics *Metrics) {
	if w == nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if logger != nil {
		w.logger = logger
	}
	if metrics != nil {
		w.metrics = metrics
	}
}

// MetricsSnapshot mengembalikan salinan metrics worker manager.
func (w *WorkerManager) MetricsSnapshot() MetricsSnapshot {
	if w == nil || w.metrics == nil {
		return MetricsSnapshot{}
	}
	return w.metrics.Snapshot()
}

// WorldID mengembalikan world identifier saat ini.
func (w *WorkerManager) WorldID() WorldID {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.worldID
}

// Register mendaftarkan worker baru ke world. Mengembalikan error jika
// worker sudah terdaftar, rank bentrok, atau melebihi batas world size.
func (w *WorkerManager) Register(identity Identity) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := w.limits.Validate(); err != nil {
		return err
	}
	if err := identity.Validate(); err != nil {
		return err
	}
	if RunID(identity.RunID) != w.worldID.RunID {
		return fmt.Errorf("%w: run ID mismatch: expected %q, got %q", errs.ErrInvalidDistributedID, w.worldID.RunID, identity.RunID)
	}
	if identity.Epoch != w.worldID.Epoch {
		return fmt.Errorf("%w: epoch mismatch: expected %d, got %d", errs.ErrInvalidDistributedID, w.worldID.Epoch, identity.Epoch)
	}
	if identity.WorldSize != w.worldID.WorldSize {
		return fmt.Errorf("%w: world size mismatch: expected %d, got %d", errs.ErrInvalidDistributedID, w.worldID.WorldSize, identity.WorldSize)
	}
	if w.worldID.WorldSize > w.limits.MaxWorldSize {
		return &ResourceLimitError{
			Limit:   "world_size",
			Actual:  int64(w.worldID.WorldSize),
			Allowed: int64(w.limits.MaxWorldSize),
		}
	}

	if existing, exists := w.members[WorkerID(identity.WorkerID)]; exists {
		// Rejoin: worker yang restart dengan identitas yang sama persis
		// (termasuk rank) boleh mendaftar ulang setelah mencapai status
		// terminal (Left/Failed). Tanpa pencocokan rank, pendaftaran ulang
		// ditolak agar satu rank tidak berpindah pemilik diam-diam.
		if existing.State == MemberStateLeft || existing.State == MemberStateFailed {
			if existing.Rank != identity.Rank {
				return fmt.Errorf("%w: rejoining worker %q must keep rank %d", errs.ErrInvalidDistributedID, identity.WorkerID, existing.Rank)
			}
			// Rank bisa sudah diambil worker live lain sesudah
			// worker ini Left (mapping dihapus saat Leave); rejoin
			// tidak boleh menimpa pemilik rank saat ini (D2-1).
			if occupant, taken := w.byRank[identity.Rank]; taken && occupant != existing {
				return fmt.Errorf("%w: rank %d already taken", errs.ErrInvalidDistributedID, identity.Rank)
			}
			now := time.Now()
			member := &Member{
				Identity: identity,
				State:    MemberStateRegistered,
				JoinedAt: now,
				LastSeen: now,
			}
			w.members[WorkerID(identity.WorkerID)] = member
			w.byRank[identity.Rank] = member
			w.version++
			return nil
		}
		return fmt.Errorf("%w: worker %q already registered", errs.ErrInvalidDistributedID, identity.WorkerID)
	}
	if _, exists := w.byRank[identity.Rank]; exists {
		return fmt.Errorf("%w: rank %d already taken", errs.ErrInvalidDistributedID, identity.Rank)
	}
	if uint32(len(w.members)) >= w.limits.MaxWorldSize {
		return &ResourceLimitError{
			Limit:   "world_size",
			Actual:  int64(len(w.members)),
			Allowed: int64(w.limits.MaxWorldSize),
		}
	}

	now := time.Now()
	member := &Member{
		Identity: identity,
		State:    MemberStateRegistered,
		JoinedAt: now,
		LastSeen: now,
	}
	w.members[WorkerID(identity.WorkerID)] = member
	w.byRank[identity.Rank] = member
	w.version++

	return nil
}

// Activate mengubah status worker menjadi Active.
func (w *WorkerManager) Activate(workerID WorkerID) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	member, ok := w.members[workerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not found", errs.ErrInvalidDistributedID, workerID)
	}
	if member.State != MemberStateRegistered && member.State != MemberStateReady {
		return fmt.Errorf("%w: cannot activate worker %q from state %s", errs.ErrInvalidState, workerID, member.State)
	}
	member.State = MemberStateActive
	member.LastSeen = time.Now()
	w.version++
	return nil
}

// Heartbeat memperbarui detak jadi worker dan penggunaan sumber daya.
func (w *WorkerManager) Heartbeat(hb Heartbeat) error {
	w.mu.Lock()
	member, ok := w.members[hb.WorkerID]
	logger := w.logger
	metrics := w.metrics
	worldID := w.worldID
	var err error
	switch {
	case !ok:
		err = fmt.Errorf("%w: worker %q not registered", errs.ErrInvalidDistributedID, hb.WorkerID)
	case member.State == MemberStateLeft || member.State == MemberStateFailed:
		err = fmt.Errorf("%w: worker %q is in terminal state %s", errs.ErrInvalidState, hb.WorkerID, member.State)
	case hb.Rank != member.Rank:
		err = fmt.Errorf("%w: heartbeat rank %d does not match registered rank %d", errs.ErrInvalidDistributedID, hb.Rank, member.Rank)
	case hb.Epoch != member.Epoch:
		err = fmt.Errorf("%w: heartbeat epoch %d does not match registered epoch %d", errs.ErrInvalidDistributedID, hb.Epoch, member.Epoch)
	case member.heartbeatSeqSeen && hb.Sequence <= member.lastHeartbeatSeq:
		err = fmt.Errorf("%w: heartbeat sequence %d is stale (last %d)", errs.ErrInvalidDistributedID, hb.Sequence, member.lastHeartbeatSeq)
	default:
		// Waktu kedatangan di penerima yang otoritatif untuk staleness:
		// timestamp pengirim tidak dipercaya verbatim (timestamp jauh di
		// masa depan akan mengenyahkan deteksi stale; timestamp nol atau
		// replay lama akan langsung menandai worker hidup sebagai gagal).
		member.LastSeen = time.Now()
		member.lastHeartbeatSeq = hb.Sequence
		member.heartbeatSeqSeen = true
		if member.State == MemberStateRegistered {
			member.State = MemberStateActive
		}
		w.version++
	}
	w.mu.Unlock()

	metrics.incHeartbeat(err == nil)
	level := EventLevelDebug
	if err != nil {
		level = EventLevelWarn
	}
	if logger == nil {
		logger = NopLogger{}
	}
	logger.LogEvent(Event{
		Time: time.Now(), Level: level, Component: "worker_manager", Name: "heartbeat",
		RunID: worldID.RunID, WorkerID: hb.WorkerID, Rank: hb.Rank, Epoch: hb.Epoch, Sequence: hb.Sequence, Err: err,
	})
	return err
}

// Leave mengubah status worker menjadi Left dan menghapusnya dari daftar rank.
func (w *WorkerManager) Leave(workerID WorkerID) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	member, ok := w.members[workerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not found", errs.ErrInvalidDistributedID, workerID)
	}
	// Leave kedua adalah no-op sukses: tanpa guard ini ia menghapus
	// mapping rank yang kini dimiliki worker lain yang mendaftar
	// ulang pada rank yang sama sesudah Leave pertama (D2-1).
	if member.State == MemberStateLeft {
		return nil
	}
	member.State = MemberStateLeft
	member.LastSeen = time.Now()
	if occupant, taken := w.byRank[member.Rank]; taken && occupant == member {
		delete(w.byRank, member.Rank)
	}
	w.version++
	return nil
}

// RemoveWorker menghapus member terminal (Left/Failed) dari registry,
// membebaskan worker ID dan rank-nya untuk dipakai ulang. Member
// non-terminal tidak dapat dihapus agar cleanup tidak membuang worker
// yang masih hidup.
func (w *WorkerManager) RemoveWorker(workerID WorkerID) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	member, ok := w.members[workerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not found", errs.ErrInvalidDistributedID, workerID)
	}
	if member.State != MemberStateLeft && member.State != MemberStateFailed {
		return fmt.Errorf("%w: cannot remove worker %q in state %s", errs.ErrInvalidState, workerID, member.State)
	}
	delete(w.members, workerID)
	if occupant, taken := w.byRank[member.Rank]; taken && occupant == member {
		delete(w.byRank, member.Rank)
	}
	w.version++
	return nil
}

// Fail menandai worker sebagai gagal.
func (w *WorkerManager) Fail(workerID WorkerID) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	member, ok := w.members[workerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not found", errs.ErrInvalidDistributedID, workerID)
	}
	member.State = MemberStateFailed
	w.version++
	return nil
}

// Member mengembalikan salinan member dengan worker ID tertentu, atau nil
// jika tidak ditemukan. Salinan aman dibaca pemanggil setelah lock dilepas;
// mutasi lewat salinan tidak mengubah state internal.
func (w *WorkerManager) Member(workerID WorkerID) *Member {
	w.mu.RLock()
	defer w.mu.RUnlock()
	member := w.members[workerID]
	if member == nil {
		return nil
	}
	memberCopy := *member
	return &memberCopy
}

// MemberByRank mengembalikan salinan member dengan rank tertentu, atau nil
// jika tidak ditemukan. Lihat Member untuk semantik salinan.
func (w *WorkerManager) MemberByRank(rank uint32) *Member {
	w.mu.RLock()
	defer w.mu.RUnlock()
	member := w.byRank[rank]
	if member == nil {
		return nil
	}
	memberCopy := *member
	return &memberCopy
}

// Members mengembalikan salinan semua member diurutkan menurut rank.
func (w *WorkerManager) Members() []*Member {
	w.mu.RLock()
	defer w.mu.RUnlock()

	result := make([]*Member, 0, len(w.members))
	for _, member := range w.members {
		memberCopy := *member
		result = append(result, &memberCopy)
	}
	for i := 0; i < len(result); i++ {
		for j := i + 1; j < len(result); j++ {
			if result[j].Rank < result[i].Rank {
				result[i], result[j] = result[j], result[i]
			}
		}
	}
	return result
}

// Len mengembalikan jumlah member aktif.
func (w *WorkerManager) Len() int {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return len(w.members)
}
