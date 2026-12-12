package inference

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func (s *RequestScheduler) waitForSpaceLocked(ctx context.Context, d time.Duration) bool {
	// Bangunkan cond.Wait secara periodik agar deadline/ctx bisa dicek.
	// Caller memegang s.mu; cond.Wait akan melepas/mengambil ulang lock.
	wake := make(chan struct{}, 1)
	done := make(chan struct{})
	go func() {
		t := time.NewTimer(d)
		defer t.Stop()
		select {
		case <-t.C:
		case <-ctx.Done():
		case <-done:
		}
		s.mu.Lock()
		s.cond.Broadcast()
		s.mu.Unlock()
		select {
		case wake <- struct{}{}:
		default:
		}
	}()
	s.cond.Wait()
	close(done)
	// best effort drain
	select {
	case <-wake:
	default:
	}
	// Loop pemanggil memeriksa ulang kondisi antrean, deadline, dan status.
	return ctx.Err() == nil && s.status == SessionStatusRunning
}

func (s *RequestScheduler) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		state := s.status
		s.mu.Unlock()
		return fmt.Errorf("%w: scheduler is not running (%s)", errs.ErrInvalidState, state)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	// drain queued
	var drained []scheduledRequest
	stopErr := fmt.Errorf("%w: scheduler stopping", errs.ErrInvalidState)
	for {
		req, dropped, ok := s.fair.PopWithDropped(time.Now())
		s.dropExpiredLocked(dropped)
		if !ok {
			break
		}
		s.adm.queuedTokens -= req.meta.Cost.TotalTokens
		if s.adm.queuedTokens < 0 {
			s.adm.queuedTokens = 0
		}
		s.adm.reservedKV -= req.meta.Cost.KVBytes
		if s.adm.reservedKV < 0 {
			s.adm.reservedKV = 0
		}
		s.adm.reservedMem -= req.meta.Cost.MemoryBytes
		if s.adm.reservedMem < 0 {
			s.adm.reservedMem = 0
		}
		s.stats.RequestsFailed++
		select {
		case req.result <- &Result{ID: req.id, Err: stopErr}:
		default:
		}
		// Duplikat yang bergabung ke eksekusi ini tidak boleh
		// menggantung menunggu hasil yang tidak akan pernah ada.
		if key := idempotencyScopeKey(req.meta); key != "" {
			for _, waiter := range s.inflight[key] {
				if waiter == req.result {
					continue
				}
				select {
				case waiter <- &Result{ID: req.id, Err: stopErr}:
				default:
				}
			}
			delete(s.inflight, key)
		}
		drained = append(drained, req)
	}
	s.cond.Broadcast()
	s.mu.Unlock()
	// Reservasi kuota untuk request yang di-drain dilepas setelah
	// lock scheduler; tanpa ini kuota tenant tetap terpakai walau
	// request tidak pernah dijalankan.
	for i := range drained {
		if drained[i].quotaRes != nil {
			drained[i].quotaRes.Release()
		}
	}
	s.wg.Wait()
	s.mu.Lock()
	select {
	case <-s.done:
	default:
		close(s.done)
	}
	s.mu.Unlock()
	return nil
}
func (s *RequestScheduler) Close() error        { return s.Stop() }
func (s *RequestScheduler) Stats() SessionStats { s.mu.Lock(); defer s.mu.Unlock(); return s.stats }
