package observability

import (
	"fmt"
	"runtime"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CollectHealth membangun snapshot konsisten dari masukan pemilik dengan
// penurunan state/ reason terdokumentasi di Validate dan kode ini.
// Antrean disalin, diurutkan nama, dan dipotong ke MaxHealthQueues.
func CollectHealth(in HealthInputs) (HealthSnapshot, error) {
	liveness := in.Liveness
	if liveness == "" {
		liveness = LivenessAlive
	}
	if !liveness.Valid() {
		return HealthSnapshot{}, fmt.Errorf("%w: unknown liveness", errs.ErrInvalidArgument)
	}
	if in.Reason != "" && !in.Reason.Valid() {
		return HealthSnapshot{}, fmt.Errorf("%w: unknown health reason", errs.ErrInvalidArgument)
	}
	w := in.Workers
	if w.Total < 0 || w.Ready < 0 || w.Loading < 0 || w.Draining < 0 || w.Unloaded < 0 || w.Expired < 0 {
		return HealthSnapshot{}, fmt.Errorf("%w: worker counts must not be negative", errs.ErrInvalidArgument)
	}
	if in.Sessions < 0 || in.CacheBytes < 0 || in.CacheCapacity < 0 {
		return HealthSnapshot{}, fmt.Errorf("%w: health counts must not be negative", errs.ErrInvalidArgument)
	}
	queues := append([]QueueSnapshot(nil), in.Queues...)
	sort.Slice(queues, func(i, j int) bool { return queues[i].Name < queues[j].Name })
	for i, q := range queues {
		if !validComponent(q.Name) || q.Depth < 0 || q.Capacity < 0 {
			return HealthSnapshot{}, fmt.Errorf("%w: invalid health queue snapshot at sorted position %d", errs.ErrInvalidArgument, i)
		}
		if i > 0 && queues[i-1].Name == q.Name {
			return HealthSnapshot{}, fmt.Errorf("%w: duplicate health queue name", errs.ErrInvalidArgument)
		}
	}
	// Saturasi dinilai atas seluruh antrean sebelum pemotongan tampilan:
	// antrean saturated yang terpotong tidak boleh hilang dari keputusan.
	saturated := false
	for _, q := range queues {
		if q.saturated() {
			saturated = true
			break
		}
	}
	truncated := 0
	if len(queues) > MaxHealthQueues {
		truncated = len(queues) - MaxHealthQueues
		queues = queues[:MaxHealthQueues]
	}
	workersDegraded := w.Total > 0 && w.Ready < w.Total
	degraded := in.Degraded || in.MemoryPressure || saturated || workersDegraded

	readiness := ReadinessNotReady
	if liveness != LivenessDead && !in.Draining && in.Ready {
		readiness = ReadinessReady
	}
	reason := deriveReason(liveness, in, readiness, degraded, saturated, workersDegraded)
	if in.Reason != "" && liveness != LivenessDead && !in.Draining {
		reason = in.Reason
	}
	goroutines := in.Goroutines
	if goroutines <= 0 {
		goroutines = runtime.NumGoroutine()
	}
	fd := FDInfo{}
	if in.FileDescriptors != nil {
		fd = *in.FileDescriptors
		if !fd.Available {
			fd.Count = 0
		}
	} else {
		fd = CollectFileDescriptors()
	}
	mappings := CollectMappings()
	if in.Mappings != nil {
		mappings = *in.Mappings
	}
	collected := in.CollectedAt
	if collected.IsZero() {
		collected = time.Now().UTC()
	}
	snap := HealthSnapshot{
		CollectedAt:     collected,
		Liveness:        liveness,
		Readiness:       readiness,
		Reason:          reason,
		Degraded:        degraded,
		Draining:        in.Draining,
		Workers:         w,
		Queues:          queues,
		TruncatedQueues: truncated,
		Sessions:        in.Sessions,
		Goroutines:      goroutines,
		FileDescriptors: fd,
		Mappings:        mappings,
		CacheBytes:      in.CacheBytes,
		CacheCapacity:   in.CacheCapacity,
	}
	snap.State = expectedState(snap.Liveness, snap.Readiness, snap.Degraded, snap.Draining)
	if err := snap.Validate(); err != nil {
		return HealthSnapshot{}, err
	}
	return snap, nil
}

func deriveReason(liveness Liveness, in HealthInputs, readiness Readiness, degraded, saturated, workersDegraded bool) HealthReason {
	switch {
	case liveness == LivenessDead:
		return HealthReasonProcessDead
	case in.Draining:
		return HealthReasonShuttingDown
	case readiness != ReadinessReady:
		if in.Workers.Total > 0 && in.Workers.Ready == 0 {
			return HealthReasonWorkerUnavailable
		}
		return HealthReasonNoModels
	case saturated:
		return HealthReasonQueueSaturated
	case in.MemoryPressure:
		return HealthReasonMemoryPressure
	case workersDegraded:
		return HealthReasonWorkerUnavailable
	case degraded:
		return HealthReasonDegraded
	default:
		return HealthReasonOK
	}
}
