package gateway

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func (r *Router) maxAttemptsEffective(req RouteRequest) int {
	if req.IdempotencyKey != "" || req.Task == TaskEmbeddings || req.AllowStreamRestart {
		return r.cfg.MaxAttempts
	}
	return 1
}

// executeOnRecovered menjalankan executeOn dengan pemulihan panic:
// executor/backend adalah kode aplikasi yang dapat panic atas
// input klien, dan runJob berjalan di goroutine internal yang
// tidak dapat di-recover pemanggil — panic yang tidak dipulihkan
// membunuh seluruh proses gateway. Panic diubah menjadi error
// job biasa (jalur retry/failover yang sama seperti kegagalan
// executor), konsisten dengan pemulihan panic scheduler/workflow
// (regresi D2-6).
func (r *Router) executeOnRecovered(ctx context.Context, cand *candidate, j *job) (result RouteResult, err error) {
	defer func() {
		if p := recover(); p != nil {
			result = RouteResult{}
			err = fmt.Errorf("%w: executor panic: %v", errs.ErrInvalidState, p)
		}
	}()
	return r.executeOn(ctx, cand, j)
}

func (r *Router) runJob(j *job) {
	defer r.wg.Done()
	cand := j.cand
	j.execStart = r.now()
	result, err := r.executeOnRecovered(j.ctx, cand, j)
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
			// Emit berjalan di goroutine sendiri dengan select terhadap
			// pipeCtx: Emit pemanggil yang menggantung pada write lambat
			// tidak lagi mengunci executeStream/slot worker selamanya.
			// (Emit bawaan SSE kini juga dibatasi deadline tulis, jadi
			// goroutine yang terblokir di sini hanya tersisa untuk Emit
			// kustom yang mengabaikan konteks.)
			emitErr := make(chan error, 1)
			go func(d string) {
				defer func() {
					if p := recover(); p != nil {
						emitErr <- fmt.Errorf("%w: emit panic: %v", errs.ErrInvalidState, p)
					}
				}()
				emitErr <- req.Emit(d)
			}(delta)
			select {
			case err := <-emitErr:
				if err != nil {
					pipeCancel()
					relayDone <- err
					return
				}
			case <-pipeCtx.Done():
				relayDone <- pipeCtx.Err()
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
