package gateway

import (
	"context"
	"errors"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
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

func (r *Router) maxAttemptsEffective(req RouteRequest) int {
	if req.IdempotencyKey != "" || req.Task == TaskEmbeddings || req.AllowStreamRestart {
		return r.cfg.MaxAttempts
	}
	return 1
}

func (r *Router) runJob(j *job) {
	defer r.wg.Done()
	cand := j.cand
	j.execStart = r.now()
	result, err := r.executeOn(j.ctx, cand, j)
	dur := r.now().Sub(j.execStart)
	var ttft time.Duration
	if j.hasFirstDelta {
		ttft = j.firstDeltaAt.Sub(j.execStart)
	}
	if err == nil {
		r.finishJob(j, cand, result, nil, dur, ttft)
		return
	}
	// Gagal: pertimbangkan retry/failover sebelum job selesai. Stream
	// yang sudah mengeluarkan delta tidak pernah dimulai ulang kecuali
	// request secara eksplisit mengizinkan restart (AllowStreamRestart).
	r.mu.Lock()
	r.recordAttemptLocked(j, cand, dur, ttft, 0, false)
	r.releaseLocked(cand, j.req)
	emittedBlocked := j.emitted && !j.req.AllowStreamRestart
	canRetry := !r.stopped && j.ctx.Err() == nil && !emittedBlocked && j.attempt < r.maxAttemptsEffective(j.req)
	if canRetry {
		j.failedFrom[cand.workerID] = true
		j.cand = nil
		j.seq = r.nextSeq
		r.nextSeq++
		j.enqueuedAt = r.now()
		j.hasFirstDelta = false
		j.firstDeltaAt = time.Time{}
		r.pending = append(r.pending, j)
		r.ensureKeyLocked(j.key)
		r.signalLocked()
		r.mu.Unlock()
		return
	}
	r.mu.Unlock()
	r.finishJob(j, cand, RouteResult{}, err, 0, 0)
}

func (r *Router) finishJob(j *job, cand *candidate, result RouteResult, err error, dur, ttft time.Duration) {
	// Reservasi dilepas pemanggil jalur sukses/gagal; jalur sukses
	// melepas di sini, jalur gagal sudah melepas sebelum finishJob.
	// Metrik percobaan gagal dicatat di runJob; sukses dicatat di sini.
	if err == nil {
		r.mu.Lock()
		r.recordAttemptLocked(j, cand, dur, ttft, int64(result.Usage.CompletionTokens), true)
		r.releaseLocked(cand, j.req)
		r.recordAffinityLocked(j.req.TenantID, j.req.SessionID, j.req.ModelID, cand.workerID)
		r.mu.Unlock()
		result.WorkerID = cand.workerID
		result.Local = cand.local
		result.Attempts = j.attempt
		j.result = result
	}
	r.mu.Lock()
	delete(r.running, j)
	r.signalLocked()
	r.mu.Unlock()
	j.done <- err
}

func (r *Router) executeOn(ctx context.Context, cand *candidate, j *job) (RouteResult, error) {
	req := j.req
	switch req.Task {
	case TaskChat:
		if req.Emit != nil {
			return r.executeStream(ctx, cand, j)
		}
		text, usage, err := cand.executor.Chat(ctx, cand.desc, req.Prompt, req.MaxTokens, req.SessionID)
		if err != nil {
			return RouteResult{}, err
		}
		return RouteResult{Text: text, Usage: usage.normalized()}, nil
	case TaskEmbeddings:
		vectors, err := r.embedOnCandidate(ctx, cand, req.TenantID, req.Inputs)
		if err != nil {
			return RouteResult{}, err
		}
		return RouteResult{Vectors: vectors}, nil
	default:
		return RouteResult{}, errs.ErrInvalidArgument
	}
}

// executeStream menjalankan executor stream ke pipe berbatas, dengan
// goroutine relay yang menulis ke Emit pemanggil (SSE). Backpressure:
// emit executor memblokir bila pipe penuh; kegagalan Emit relay
// membatalkan pipeCtx sehingga emit produser berhenti dan executor
// yang menghormati error emit ikut berhenti. Relay wajib selesai
// sebelum executeStream kembali (tidak ada goroutine bocor).
func (r *Router) executeStream(ctx context.Context, cand *candidate, j *job) (RouteResult, error) {
	req := j.req
	pipe := newStreamPipe(r.cfg.StreamBufferItems, r.cfg.StreamBufferBytes)
	pipeCtx, pipeCancel := context.WithCancel(ctx)
	defer pipeCancel()

	relayDone := make(chan error, 1)
	go func() {
		for {
			delta, ok := pipe.recv(pipeCtx)
			if !ok {
				relayDone <- nil
				return
			}
			if err := req.Emit(delta); err != nil {
				pipeCancel()
				relayDone <- err
				return
			}
		}
	}()

	emit := func(delta string) error {
		if delta != "" {
			j.emitted = true
			if !j.hasFirstDelta {
				j.hasFirstDelta = true
				j.firstDeltaAt = r.now()
			}
		}
		return pipe.emit(pipeCtx, delta)
	}
	usage, err := cand.executor.ChatStream(ctx, cand.desc, req.Prompt, req.MaxTokens, req.SessionID, emit)
	pipe.close()
	relayErr := <-relayDone
	if relayErr != nil && (err == nil || errors.Is(err, context.Canceled)) {
		// Kegagalan relay (Emit klien) adalah penyebab utamanya:
		// executor berhenti karena pipeCtx dibatalkan relay, jadi
		// error relay yang bermakna dilaporkan, bukan Canceled generik.
		return RouteResult{}, relayErr
	}
	if err != nil {
		return RouteResult{}, err
	}
	return RouteResult{Usage: usage.normalized()}, nil
}

func (r *Router) embedOnCandidate(ctx context.Context, cand *candidate, tenantID string, inputs []string) ([][]float64, error) {
	if r.cfg.EmbedBatching != nil && len(inputs) == 1 {
		batcher, err := r.batcherFor(cand, tenantID)
		if err != nil {
			return nil, err
		}
		vec, err := batcher.EmbedOne(ctx, inputs[0])
		if err != nil {
			return nil, err
		}
		return [][]float64{vec}, nil
	}
	return cand.executor.Embed(ctx, cand.desc, inputs)
}

type executorEmbedAdapter struct {
	exec WorkerExecutor
	desc CapabilityDescriptor
}

func (a executorEmbedAdapter) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	return a.exec.Embed(ctx, a.desc, inputs)
}

func (r *Router) batcherFor(cand *candidate, tenantID string) (*EmbedBatcher, error) {
	// Batcher dipartisi per tenant (T22.4) agar request satu tenant
	// tidak pernah tergabung ke batch eksekusi tenant lain.
	key := tenantID + "|" + cand.workerID + "@" + cand.desc.Digest()
	r.batchMu.Lock()
	defer r.batchMu.Unlock()
	if b, ok := r.batchers[key]; ok {
		return b, nil
	}
	b, err := NewEmbedBatcher(executorEmbedAdapter{exec: cand.executor, desc: cand.desc}, *r.cfg.EmbedBatching)
	if err != nil {
		return nil, err
	}
	r.batchers[key] = b
	return b, nil
}

// Stop menghentikan penerimaan job baru, membatalkan job antre, dan
// menunggu job berjalan selesai atau ctx-nya habis (lalu membatalkan
// context job yang berjalan). Aman dipanggil lebih dari sekali.
func (r *Router) Stop(ctx context.Context) error {
	r.mu.Lock()
	if r.stopped {
		r.mu.Unlock()
		// Stop konkuren/kedua menghormati ctx pemanggilnya sendiri,
		// bukan memblokir mengikuti Stop pertama tanpa batas.
		select {
		case <-r.dispDone:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	r.stopped = true
	queued := r.pending
	r.pending = nil
	r.rrKeys = nil
	r.lastKey = ""
	close(r.stopCh)
	r.signalLocked()
	runningCancels := make([]context.CancelFunc, 0, len(r.running))
	for _, cancel := range r.running {
		runningCancels = append(runningCancels, cancel)
	}
	r.mu.Unlock()

	for _, j := range queued {
		j.done <- ErrRouterStopped
		j.cancel()
	}

	waitDone := make(chan struct{})
	go func() {
		r.wg.Wait()
		close(waitDone)
	}()
	select {
	case <-waitDone:
		select {
		case <-r.dispDone:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	case <-ctx.Done():
		for _, cancel := range runningCancels {
			cancel()
		}
		// Executor yang mengabaikan cancellation tidak boleh membuat
		// Stop hang tanpa batas: kembalikan error ctx; goroutine
		// penunggu penyelesaian tetap berjalan di latar belakang
		// sampai job yang macet itu benar-benar selesai.
		return ctx.Err()
	}
}

// addLocalIfAbsent menambahkan backend lokal dari Server.SetRouter bila
// model belum punya entri lokal di router.
func (r *Router) addLocalIfAbsent(modelID string, lb LocalBackend) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.locals[modelID]; exists {
		return
	}
	if err := lb.validate(modelID); err != nil {
		return
	}
	r.locals[modelID] = r.newLocalState(modelID, lb)
}
