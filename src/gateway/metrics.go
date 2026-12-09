package gateway

import (
	"sort"
	"time"
)

// WorkerMetrics adalah agregat eksekusi satu workerState (satu worker
// untuk satu model; lokal mempunyai satu state per model).
type WorkerMetrics struct {
	WorkerID       string `json:"worker_id"`
	ModelID        string `json:"model_id"`
	Local          bool   `json:"local"`
	Active         int    `json:"active"`
	PeakConcurrent int    `json:"peak_concurrent"`
	MaxConcurrent  int    `json:"max_concurrent"`
	// Utilization adalah Active/MaxConcurrent pada saat snapshot
	// (0 bila MaxConcurrent tidak dinyatakan). Ini rasio sesaat,
	// bukan rata-rata historis.
	Utilization     float64 `json:"utilization"`
	ReservedBytes   int64   `json:"reserved_bytes"`
	MemoryBytes     int64   `json:"memory_bytes"`
	Completed       int64   `json:"completed"`
	Failed          int64   `json:"failed"`
	Tokens          int64   `json:"tokens"`
	TokensPerSecond float64 `json:"tokens_per_second"`
	// Rata-rata dalam milidetik; nol bila tidak ada sampel.
	AvgExecMillis       float64 `json:"avg_exec_millis"`
	AvgFirstTokenMillis float64 `json:"avg_first_token_millis"`
	FirstTokenSamples   int64   `json:"first_token_samples"`
	AvgQueueWaitMillis  float64 `json:"avg_queue_wait_millis"`
	QueueWaitSamples    int64   `json:"queue_wait_samples"`
}

// RouterMetrics adalah snapshot metrik router: counter request,
// keputusan routing, dan agregat per worker. Semua durasi diukur
// dengan jam router (dapat diinject di test).
type RouterMetrics struct {
	Submitted     int64           `json:"submitted"`
	Completed     int64           `json:"completed"`
	Failed        int64           `json:"failed"`
	Pending       int64           `json:"pending"`
	LocalPicks    int64           `json:"local_picks"`
	WorkerPicks   int64           `json:"worker_picks"`
	AffinityPicks int64           `json:"affinity_picks"`
	Workers       []WorkerMetrics `json:"workers"`
}

// Metrics mengembalikan snapshot metrik router saat ini.
func (r *Router) Metrics() RouterMetrics {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := RouterMetrics{
		Submitted:     r.submitted.Load(),
		Completed:     r.completed.Load(),
		Failed:        r.failed.Load(),
		Pending:       int64(len(r.pending)),
		LocalPicks:    r.picksLocal,
		WorkerPicks:   r.picksWorker,
		AffinityPicks: r.picksAffinity,
	}
	appendState := func(st *workerState) {
		totalAttempts := st.completed + st.failed
		snapshot := WorkerMetrics{
			WorkerID:       st.desc.WorkerID,
			ModelID:        st.desc.ModelID,
			Local:          st.local,
			Active:         st.active,
			PeakConcurrent: st.peak,
			MaxConcurrent:  st.desc.MaxConcurrent,
			ReservedBytes:  st.reserved,
			MemoryBytes:    st.desc.MemoryBytes,
			Completed:      st.completed,
			Failed:         st.failed,
			Tokens:         st.tokens,
		}
		if st.desc.MaxConcurrent > 0 {
			snapshot.Utilization = float64(st.active) / float64(st.desc.MaxConcurrent)
		}
		if totalAttempts > 0 && st.execNanos > 0 {
			snapshot.AvgExecMillis = float64(st.execNanos) / float64(totalAttempts) / float64(time.Millisecond)
			if st.execNanos > 0 {
				snapshot.TokensPerSecond = float64(st.tokens) / (float64(st.execNanos) / float64(time.Second))
			}
		}
		if st.firstTokenCount > 0 {
			snapshot.AvgFirstTokenMillis = float64(st.firstTokenNanos) / float64(st.firstTokenCount) / float64(time.Millisecond)
			snapshot.FirstTokenSamples = st.firstTokenCount
		}
		if st.queueWaitCount > 0 {
			snapshot.AvgQueueWaitMillis = float64(st.queueWaitNanos) / float64(st.queueWaitCount) / float64(time.Millisecond)
			snapshot.QueueWaitSamples = st.queueWaitCount
		}
		out.Workers = append(out.Workers, snapshot)
	}
	for _, st := range r.workers {
		appendState(st)
	}
	for _, st := range r.locals {
		appendState(st)
	}
	sort.Slice(out.Workers, func(i, j int) bool {
		if out.Workers[i].WorkerID != out.Workers[j].WorkerID {
			return out.Workers[i].WorkerID < out.Workers[j].WorkerID
		}
		return out.Workers[i].ModelID < out.Workers[j].ModelID
	})
	return out
}

// recordAttemptLocked mencatat satu percobaan eksekusi ke metrik worker.
// Dipanggil dengan r.mu terpegang.
func (r *Router) recordAttemptLocked(j *job, cand *candidate, dur, ttft time.Duration, tokens int64, success bool) {
	st := cand.state
	if success {
		st.completed++
	} else {
		st.failed++
	}
	st.tokens += tokens
	st.execNanos += dur.Nanoseconds()
	if j.hasFirstDelta {
		st.firstTokenNanos += ttft.Nanoseconds()
		st.firstTokenCount++
	}
	st.queueWaitNanos += j.queueWait.Nanoseconds()
	st.queueWaitCount++
}
