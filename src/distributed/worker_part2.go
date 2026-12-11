package distributed

import (
	"time"
)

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
	stale := make([]WorkerID, 0)
	logger := w.logger
	if logger == nil {
		logger = NopLogger{}
	}
	metrics := w.metrics
	worldID := w.worldID
	// Event dikumpulkan di bawah lock tetapi di-log sesudah unlock:
	// Logger adalah callback pemakai yang dapat re-enter manager
	// (mis. memanggil HealthSnapshot yang mengambil RLock), dan mutex
	// tidak reentrant — memanggilnya di bawah Lock akan deadlock.
	var events []Event
	for _, member := range w.members {
		if member.State == MemberStateFailed || member.State == MemberStateLeft {
			continue
		}
		if now.Sub(member.LastSeen) > w.limits.HeartbeatTimeout {
			member.State = MemberStateFailed
			stale = append(stale, WorkerID(member.WorkerID))
			w.version++
			if metrics != nil {
				metrics.staleDetected.Add(1)
			}
			events = append(events, Event{
				Time: now, Level: EventLevelWarn, Component: "worker_manager", Name: "worker_stale",
				RunID: worldID.RunID, WorkerID: WorkerID(member.WorkerID), Rank: member.Rank, Epoch: member.Epoch,
				Fields: map[string]any{"last_seen": member.LastSeen, "timeout": w.limits.HeartbeatTimeout.String()},
			})
		}
	}
	w.mu.Unlock()
	for _, event := range events {
		logger.LogEvent(event)
	}
	return stale
}

// HealthSnapshot mengembalikan ringkasan kesehatan cluster saat ini.
func (w *WorkerManager) HealthSnapshot(now time.Time) ClusterHealth {
	if w == nil {
		return ClusterHealth{Status: HealthStatusUnknown, GeneratedAt: now}
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	health := ClusterHealth{
		RunID: w.worldID.RunID, Epoch: w.worldID.Epoch, WorldSize: w.worldID.WorldSize,
		GeneratedAt: now, Metrics: w.metrics.Snapshot(),
	}
	for _, member := range w.members {
		stale := member.State != MemberStateFailed && member.State != MemberStateLeft && now.Sub(member.LastSeen) > w.limits.HeartbeatTimeout
		if member.State == MemberStateActive || member.State == MemberStateRegistered || member.State == MemberStateReady {
			if stale {
				health.Stale++
			} else {
				health.Active++
			}
		}
		if member.State == MemberStateFailed || stale {
			health.Failed++
		}
		health.Workers = append(health.Workers, WorkerHealth{
			WorkerID: WorkerID(member.WorkerID), Rank: member.Rank, State: member.State, LastSeen: member.LastSeen, Stale: stale,
		})
	}
	switch {
	case health.Failed > 0:
		health.Status = HealthStatusUnhealthy
	case len(health.Workers) == 0:
		health.Status = HealthStatusUnknown
	case health.Active == len(health.Workers):
		health.Status = HealthStatusHealthy
	default:
		health.Status = HealthStatusDegraded
	}
	return health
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
