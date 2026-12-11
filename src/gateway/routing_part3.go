package gateway

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func (r *Router) executeOnce(ctx context.Context, req RouteRequest) (RouteResult, error) {
	jobCtx, cancel := context.WithCancel(ctx)
	j := &job{
		req: req, ctx: jobCtx, cancel: cancel,
		done: make(chan error, 1), key: req.queueKey(),
		failedFrom: map[string]bool{},
	}

	r.mu.Lock()
	if r.stopped {
		r.mu.Unlock()
		cancel()
		return RouteResult{}, ErrRouterStopped
	}
	// Cek kandidat tanpa slot: tidak ada kandidat sama sekali bukan
	// alasan antre sampai deadline.
	if !r.hasAnyCandidateLocked(jobCtx, req) {
		r.mu.Unlock()
		cancel()
		return RouteResult{}, fmt.Errorf("%w: model %q task %q", ErrNoEligibleWorker, req.ModelID, req.Task)
	}
	if len(r.pending) >= r.cfg.MaxQueue || r.countKeyLocked(j.key) >= r.cfg.MaxPerKey {
		r.mu.Unlock()
		cancel()
		return RouteResult{}, fmt.Errorf("%w: %w: queue is full", errs.ErrResourceExhausted, ErrQueueFull)
	}
	j.seq = r.nextSeq
	r.nextSeq++
	j.enqueuedAt = r.now()
	r.pending = append(r.pending, j)
	r.ensureKeyLocked(j.key)
	r.submitted.Add(1)
	r.signalLocked()
	r.mu.Unlock()

	select {
	case err := <-j.done:
		if err != nil {
			r.failed.Add(1)
			return RouteResult{}, err
		}
		r.completed.Add(1)
		return cloneResult(j.result), nil
	case <-ctx.Done():
		// Bila masih antre, hapus agar tidak pernah dieksekusi. Bila
		// sudah berjalan, jobCtx ikut batal dan tunggu hasilnya.
		r.mu.Lock()
		removed := r.removePendingLocked(j)
		if removed {
			r.signalLocked()
		}
		r.mu.Unlock()
		if removed {
			j.cancel()
			r.failed.Add(1)
			return RouteResult{}, ctx.Err()
		}
		err := <-j.done
		r.failed.Add(1)
		if err != nil {
			return RouteResult{}, err
		}
		return RouteResult{}, ctx.Err()
	}
}
