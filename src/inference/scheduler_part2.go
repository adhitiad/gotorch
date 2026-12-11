package inference

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func (s *RequestScheduler) run(req scheduledRequest) {
	finish := func(res *Result) {
		if req.quotaRes != nil {
			req.quotaRes.Release()
		}
		s.mu.Lock()
		s.stats.ActiveRequests--
		s.adm.activeRequests--
		if s.adm.activeRequests < 0 {
			s.adm.activeRequests = 0
		}
		s.classActive[req.meta.Class]--
		if s.classActive[req.meta.Class] < 0 {
			s.classActive[req.meta.Class] = 0
		}
		s.adm.activeTokens -= req.meta.Cost.TotalTokens
		if s.adm.activeTokens < 0 {
			s.adm.activeTokens = 0
		}
		s.adm.reservedKV -= req.meta.Cost.KVBytes
		if s.adm.reservedKV < 0 {
			s.adm.reservedKV = 0
		}
		s.adm.reservedMem -= req.meta.Cost.MemoryBytes
		if s.adm.reservedMem < 0 {
			s.adm.reservedMem = 0
		}
		if res.Err != nil {
			s.stats.RequestsFailed++
		} else {
			s.stats.RequestsCompleted++
		}
		if key := idempotencyScopeKey(req.meta); key != "" {
			s.storeCompletedLocked(key, res)
			// Waiter duplikat menerima hasil yang sama; kanal primer
			// dikirim di bawah dan tidak boleh menerima dua kali.
			for _, waiter := range s.inflight[key] {
				if waiter == req.result {
					continue
				}
				select {
				case waiter <- res:
				default:
				}
			}
			delete(s.inflight, key)
		}
		s.cond.Broadcast()
		s.mu.Unlock()
		select {
		case req.result <- res:
		default:
		}
	}
	if err := req.ctx.Err(); err != nil {
		finish(&Result{ID: req.id, Err: err})
		return
	}
	if !req.meta.Deadline.IsZero() && time.Now().After(req.meta.Deadline) {
		finish(&Result{ID: req.id, Err: fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)})
		return
	}
	out, err := s.infer(req.ctx, req.input)
	finish(&Result{ID: req.id, Data: out, Err: err})
}
