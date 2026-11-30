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
}

// NewWorkerManager membuat WorkerManager baru.
func NewWorkerManager(worldID WorldID, limits ResourceLimits) *WorkerManager {
	return &WorkerManager{
		limits:  limits,
		members: make(map[WorkerID]*Member),
		byRank:  make(map[uint32]*Member),
		worldID: worldID,
		version: 0,
	}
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

	if _, exists := w.members[WorkerID(identity.WorkerID)]; exists {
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
	defer w.mu.Unlock()

	member, ok := w.members[hb.WorkerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not registered", errs.ErrInvalidDistributedID, hb.WorkerID)
	}
	if member.State == MemberStateLeft || member.State == MemberStateFailed {
		return fmt.Errorf("%w: worker %q is in terminal state %s", errs.ErrInvalidState, hb.WorkerID, member.State)
	}
	if hb.Rank != member.Rank {
		return fmt.Errorf("%w: heartbeat rank %d does not match registered rank %d", errs.ErrInvalidDistributedID, hb.Rank, member.Rank)
	}
	if hb.Epoch != member.Epoch {
		return fmt.Errorf("%w: heartbeat epoch %d does not match registered epoch %d", errs.ErrInvalidDistributedID, hb.Epoch, member.Epoch)
	}

	member.LastSeen = hb.Timestamp
	if member.State == MemberStateRegistered {
		member.State = MemberStateActive
	}
	w.version++
	return nil
}

// Leave mengubah status worker menjadi Left dan menghapusnya dari daftar rank.
func (w *WorkerManager) Leave(workerID WorkerID) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	member, ok := w.members[workerID]
	if !ok {
		return fmt.Errorf("%w: worker %q not found", errs.ErrInvalidDistributedID, workerID)
	}
	member.State = MemberStateLeft
	member.LastSeen = time.Now()
	delete(w.byRank, member.Rank)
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

// Member mengembalikan member dengan worker ID tertentu, atau nil jika tidak ditemukan.
func (w *WorkerManager) Member(workerID WorkerID) *Member {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.members[workerID]
}

// MemberByRank mengembalikan member dengan rank tertentu, atau nil jika tidak ditemukan.
func (w *WorkerManager) MemberByRank(rank uint32) *Member {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.byRank[rank]
}

// Members mengembalikan salinan semua member diurutkan menurut rank.
func (w *WorkerManager) Members() []*Member {
	w.mu.RLock()
	defer w.mu.RUnlock()

	result := make([]*Member, 0, len(w.members))
	for _, member := range w.members {
		result = append(result, member)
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

// Version mengembalikan versi membership saat ini (berubah setiap ada perubahan).
func (w *WorkerManager) Version() uint64 {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.version
}

// Snapshot mengembalikan salinan semua identitas member untuk validasi.
func (w *WorkerManager) Snapshot() []Identity {
	w.mu.RLock()
	defer w.mu.RUnlock()

	result := make([]Identity, 0, len(w.members))
	for _, member := range w.members {
		result = append(result, member.Identity)
	}
	return result
}

// CheckStale mendeteksi worker yang sudah tidak mengirim heartbeat dalam
// batas HeartbeatTimeout dan menandai mereka sebagai Failed.
func (w *WorkerManager) CheckStale(now time.Time) []WorkerID {
	w.mu.Lock()
	defer w.mu.Unlock()

	var stale []WorkerID
	for _, member := range w.members {
		if member.State == MemberStateFailed || member.State == MemberStateLeft {
			continue
		}
		if now.Sub(member.LastSeen) > w.limits.HeartbeatTimeout {
			member.State = MemberStateFailed
			stale = append(stale, WorkerID(member.WorkerID))
			w.version++
		}
	}
	return stale
}

// NextSequence mengembalikan sequence number berikutnya untuk pesan keluar.
func (w *WorkerManager) NextSequence() uint64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.nextSeq++
	return w.nextSeq
}

// CheckResourceUse memeriksa apakah penggunaan sumber daya melebihi batas.
func (w *WorkerManager) CheckResourceUse(use ResourceUse) error {
	if use.MemUsedBytes > w.limits.MaxTensorBytes {
		return &ResourceLimitError{
			Limit:   "memory_used",
			Actual:  use.MemUsedBytes,
			Allowed: w.limits.MaxTensorBytes,
		}
	}
	return nil
}

// IsStale melaporkan apakah worker dianggap mati berdasarkan waktu terakhir dilihat.
func (w *WorkerManager) IsStale(workerID WorkerID, now time.Time) bool {
	w.mu.RLock()
	defer w.mu.RUnlock()

	member, ok := w.members[workerID]
	if !ok {
		return true
	}
	return now.Sub(member.LastSeen) > w.limits.HeartbeatTimeout
}
