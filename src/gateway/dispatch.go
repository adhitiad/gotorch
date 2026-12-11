package gateway

import (
	"context"
	"sort"
)

// --- utilitas kunci antrean (fairness) ---

func (r *Router) signalLocked() {
	close(r.notify)
	r.notify = make(chan struct{})
}

func (r *Router) ensureKeyLocked(key string) {
	for _, k := range r.rrKeys {
		if k == key {
			return
		}
	}
	r.rrKeys = append(r.rrKeys, key)
}

func (r *Router) removeKeyLocked(key string) bool {
	for i, k := range r.rrKeys {
		if k != key {
			continue
		}
		r.rrKeys = append(r.rrKeys[:i], r.rrKeys[i+1:]...)
		return true
	}
	return false
}

func (r *Router) countKeyLocked(key string) int {
	n := 0
	for _, j := range r.pending {
		if j.key == key {
			n++
		}
	}
	return n
}

func (r *Router) removePendingLocked(target *job) bool {
	for i, j := range r.pending {
		if j != target {
			continue
		}
		r.pending = append(r.pending[:i], r.pending[i+1:]...)
		if r.countKeyLocked(target.key) == 0 {
			r.removeKeyLocked(target.key)
		}
		return true
	}
	return false
}

// fairOrderLocked mengurutkan pending: putaran kunci dimulai setelah
// kunci yang terakhir dilayani (lastKey), di dalam kunci urut seq submisi.
// Menyimpan nama kunci (bukan indeks) membuat giliran tetap benar walau
// kunci-kunci baru masuk setelah job terakhir ter-dispatch.
func (r *Router) fairOrderLocked() []*job {
	if len(r.pending) == 0 {
		return nil
	}
	start := 0
	for i, k := range r.rrKeys {
		if k == r.lastKey {
			start = i + 1
			break
		}
	}
	orderedKeys := make([]string, 0, len(r.rrKeys))
	for i := range r.rrKeys {
		orderedKeys = append(orderedKeys, r.rrKeys[(start+i)%len(r.rrKeys)])
	}
	out := make([]*job, 0, len(r.pending))
	for _, key := range orderedKeys {
		for _, j := range r.pending {
			if j.key == key {
				out = append(out, j)
			}
		}
	}
	return out
}

func (r *Router) advanceAfterLocked(key string) {
	r.lastKey = key
}

// --- pemilihan kandidat ---

// mode pemeriksaan kandidat.
const (
	candEligibilityOnly = iota // abaikan slot & memori jalan (hanya kompatibilitas)
	candMemoryFit              // + estimasi memori harus muat kapasitas
	candFull                   // + slot konkurensi bebas
)

func (r *Router) localCandidateLocked(req RouteRequest, mode int) (*candidate, bool) {
	if r.cfg.Policy == PolicyWorkersOnly {
		return nil, false
	}
	st, ok := r.locals[req.ModelID]
	if !ok {
		return nil, false
	}
	desc := st.desc
	if !desc.HasTask(req.Task) {
		return nil, false
	}
	if req.Platform != "" && desc.Platform != req.Platform {
		return nil, false
	}
	if req.Quantization != "" && desc.Quantization != req.Quantization {
		return nil, false
	}
	if desc.ContextLimit > 0 && desc.ContextLimit < req.MinContextLimit {
		return nil, false
	}
	if !desc.HasOperators(req.RequiredOperators) {
		return nil, false
	}
	if mode >= candMemoryFit && !r.memFitLocked(st, req) {
		return nil, false
	}
	if mode >= candFull && !r.slotFreeLocked(st, req) {
		return nil, false
	}
	return &candidate{workerID: "local", desc: desc, state: st, executor: st.executor, local: true}, true
}

func (r *Router) memFitLocked(st *workerState, req RouteRequest) bool {
	return st.desc.MemoryBytes == 0 || req.memoryEstimate() <= st.desc.MemoryBytes
}

func (r *Router) slotFreeLocked(st *workerState, req RouteRequest) bool {
	if st.active >= st.maxConcurrent() {
		return false
	}
	if st.desc.MemoryBytes > 0 && st.reserved+req.memoryEstimate() > st.desc.MemoryBytes {
		return false
	}
	return true
}

func (r *Router) workerCandidatesLocked(ctx context.Context, req RouteRequest, j *job, mode int) []*candidate {
	if r.cfg.Policy == PolicyLocalOnly || r.cfg.Directory == nil {
		return nil
	}
	q := EligibilityQuery{
		ModelID:          req.ModelID,
		Task:             req.Task,
		MinContextLimit:  req.MinContextLimit,
		Platform:         req.Platform,
		Quantization:     req.Quantization,
		RequiredOperator: append([]string(nil), req.RequiredOperators...),
	}
	eligible, err := r.cfg.Directory.Eligible(ctx, q)
	if err != nil {
		return nil
	}
	out := make([]*candidate, 0, len(eligible))
	for _, desc := range eligible {
		executor, ok := r.cfg.Executors[desc.WorkerID]
		if !ok || executor == nil {
			continue
		}
		if j != nil && j.failedFrom[desc.WorkerID] {
			continue
		}
		st := r.workers[desc.WorkerID]
		if st == nil {
			st = &workerState{desc: desc, executor: executor}
			r.workers[desc.WorkerID] = st
		} else {
			st.desc = desc
			st.executor = executor
		}
		if mode >= candMemoryFit && !r.memFitLocked(st, req) {
			continue
		}
		if mode >= candFull && !r.slotFreeLocked(st, req) {
			continue
		}
		out = append(out, &candidate{workerID: desc.WorkerID, desc: desc, state: st, executor: executor})
	}
	sort.Slice(out, func(i, k int) bool { return out[i].workerID < out[k].workerID })
	return out
}

func leastLoaded(cands []*candidate) *candidate {
	var best *candidate
	bestNum, bestDen := 0, 1
	for _, c := range cands {
		num, den := c.state.active, c.state.maxConcurrent()
		if best == nil || num*bestDen < bestNum*den {
			best, bestNum, bestDen = c, num, den
		}
	}
	return best
}

// pickLocked memilih dan mereservasi kandidat untuk job (slot+memori).
// Dipanggil dengan r.mu terpegang. Urutan: afinita sesi yang masih
// eligible menang atas preferensi kebijakan; bila tidak ada afinita,
// kebijakan menentukan (lokal dulu untuk local_first, dsb).
func (r *Router) pickLocked(j *job) *candidate {
	req := j.req
	var localCand *candidate
	if cand, ok := r.localCandidateLocked(req, candFull); ok {
		localCand = cand
	}
	var workerCands []*candidate
	if r.cfg.Policy != PolicyLocalOnly {
		workerCands = r.workerCandidatesLocked(j.ctx, req, j, candFull)
	}

	// Afinita: worker sesi terakhir yang masih ada di kandidat ber-slot.
	if want := r.affinityWorkerLocked(req.TenantID, req.SessionID, req.ModelID); want != "" {
		if localCand != nil && want == localCand.workerID {
			r.picksAffinity++
			r.reserveLocked(localCand, req)
			return localCand
		}
		for _, cand := range workerCands {
			if cand.workerID == want {
				r.picksAffinity++
				r.reserveLocked(cand, req)
				return cand
			}
		}
		// Worker afinita tidak eligible/slot penuh: jatuh ke kebijakan
		// dan afinita akan mengikuti eksekusi sukses berikutnya.
	}

	var chosen *candidate
	switch r.cfg.Policy {
	case PolicyLocalOnly:
		chosen = localCand
	case PolicyWorkersOnly:
		chosen = leastLoaded(workerCands)
	case PolicyLeastLoaded:
		all := workerCands
		if localCand != nil {
			all = append([]*candidate{localCand}, all...)
		}
		chosen = leastLoaded(all)
	default: // local_first
		if localCand != nil {
			chosen = localCand
		} else {
			chosen = leastLoaded(workerCands)
		}
	}
	if chosen == nil {
		return nil
	}
	if chosen.local {
		r.picksLocal++
	} else {
		r.picksWorker++
	}
	r.reserveLocked(chosen, req)
	return chosen
}

func (r *Router) reserveLocked(cand *candidate, req RouteRequest) {
	cand.state.active++
	if cand.state.active > cand.state.peak {
		cand.state.peak = cand.state.active
	}
	cand.state.reserved += req.memoryEstimate()
}

func (r *Router) releaseLocked(cand *candidate, req RouteRequest) {
	cand.state.active--
	cand.state.reserved -= req.memoryEstimate()
	if cand.state.reserved < 0 {
		cand.state.reserved = 0
	}
}

// hasAnyCandidateLocked memeriksa keberadaan kandidat tanpa syarat slot
// (untuk penolakan awal ErrNoEligibleWorker, bukan antre tanpa akhir).
func (r *Router) hasAnyCandidateLocked(ctx context.Context, req RouteRequest) bool {
	if _, ok := r.localCandidateLocked(req, candMemoryFit); ok {
		return true
	}
	return len(r.workerCandidatesLocked(ctx, req, nil, candMemoryFit)) > 0
}

// --- dispatcher ---

func (r *Router) dispatchLoop() {
	defer close(r.dispDone)
	for {
		r.mu.Lock()
		if r.stopped && len(r.pending) == 0 {
			r.mu.Unlock()
			return
		}
		r.purgeCancelledLocked()
		picked := r.tryDispatchLocked()
		if picked {
			r.mu.Unlock()
			continue
		}
		waitCh := r.notify
		r.mu.Unlock()
		select {
		case <-waitCh:
		case <-r.stopCh:
		}
	}
}

func (r *Router) purgeCancelledLocked() {
	kept := make([]*job, 0, len(r.pending))
	changed := false
	for _, j := range r.pending {
		if err := j.ctx.Err(); err != nil {
			j.done <- err
			j.cancel()
			changed = true
			continue
		}
		kept = append(kept, j)
	}
	if !changed {
		return
	}
	r.pending = kept
	// Bangun ulang daftar kunci dari job yang tersisa, menjaga urutan.
	keys := make([]string, 0, len(r.rrKeys))
	for _, k := range r.rrKeys {
		for _, j := range kept {
			if j.key == k {
				keys = append(keys, k)
				break
			}
		}
	}
	r.rrKeys = keys
}

func (r *Router) tryDispatchLocked() bool {
	for _, j := range r.fairOrderLocked() {
		cand := r.pickLocked(j)
		if cand == nil {
			continue
		}
		r.removePendingLocked(j)
		r.advanceAfterLocked(j.key)
		j.queueWait = r.now().Sub(j.enqueuedAt)
		j.cand = cand
		j.attempt++
		r.running[j] = j.cancel
		r.wg.Add(1)
		go r.runJob(j)
		return true
	}
	return false
}
