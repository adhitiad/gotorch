package inference

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quota"
)

func (s *RequestScheduler) Submit(ctx context.Context, input any) (<-chan *Result, error) {
	return s.SubmitRequest(ctx, input, RequestMeta{})
}
func (s *RequestScheduler) SubmitRequest(ctx context.Context, input any, meta RequestMeta) (<-chan *Result, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	meta = meta.withDefaults()
	tenant, err := resolveRequestTenant(ctx, meta.Tenant)
	if err != nil {
		return nil, err
	}
	meta.Tenant = tenant
	idemKey := idempotencyScopeKey(meta)

	maxWait := s.cfg.MaxWait
	if s.admission.DefaultQueueWait > 0 {
		maxWait = s.admission.DefaultQueueWait
	}
	if !meta.Deadline.IsZero() {
		until := time.Until(meta.Deadline)
		if until <= 0 {
			return nil, fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)
		}
		if maxWait == 0 || until < maxWait {
			maxWait = until
		}
	}
	deadline := time.Now().Add(maxWait)
	s.mu.Lock()
	for {
		if s.status != SessionStatusRunning {
			state := s.status
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler is not running (%s)", errs.ErrInvalidState, state)
		}
		queueLimit := s.admission.MaxQueue
		if queueLimit < 0 {
			queueLimit = 0
		}
		activeHasSpace := (s.admission.MaxActiveRequests <= 0 || s.adm.activeRequests < s.admission.MaxActiveRequests) &&
			(s.admission.MaxActiveTokens <= 0 || s.adm.activeTokens+meta.Cost.TotalTokens <= s.admission.MaxActiveTokens)
		hasSpace := (s.fair.Len() < queueLimit || (queueLimit == 0 && s.fair.Len() == 0 && s.adm.activeRequests < s.cfg.Workers)) && activeHasSpace
		if err := s.admit(meta, s.fair.Len(), maxWait); err != nil {
			if !(!hasSpace && maxWait > 0 && errors.Is(err, errs.ErrResourceExhausted)) {
				// if queue is full and wait allowed, fall through to wait
				if s.fair.Len() >= queueLimit && maxWait > 0 && errors.Is(err, errs.ErrResourceExhausted) {
					// wait below
				} else {
					s.stats.RequestsRejected++
					s.mu.Unlock()
					return nil, err
				}
			}
		} else if hasSpace {
			if idemKey != "" {
				if r, ok := s.completed[idemKey]; ok && r != nil {
					ch := make(chan *Result, 1)
					ch <- r
					s.mu.Unlock()
					return ch, nil
				}
				if waiters, ok := s.inflight[idemKey]; ok && len(waiters) > 0 {
					dup := make(chan *Result, 1)
					s.inflight[idemKey] = append(waiters, dup)
					s.mu.Unlock()
					return dup, nil
				}
			}
			var quotaRes *quota.Reservation
			if s.admission.Quota != nil {
				res, qerr := s.admission.Quota.Reserve(ctx, quotaCostsFor(meta), quota.ReserveOptions{IdempotencyKey: meta.IdempotencyKey})
				if qerr != nil {
					s.stats.RequestsRejected++
					s.mu.Unlock()
					return nil, qerr
				}
				quotaRes = res
			}
			id := s.nextID.Add(1)
			s.stats.RequestsSubmitted++
			s.adm.queuedTokens += meta.Cost.TotalTokens
			s.adm.reservedKV += meta.Cost.KVBytes
			s.adm.reservedMem += meta.Cost.MemoryBytes
			req := scheduledRequest{ctx: ctx, id: id, input: input, meta: meta, result: make(chan *Result, 1), quotaRes: quotaRes}
			// FairQueue limit 0 dipakai untuk mode no-buffer; izinkan satu handoff item.
			if queueLimit == 0 {
				s.fair.limit = 1
			}
			if err := s.fair.Push(req, time.Now()); err != nil {
				if queueLimit == 0 {
					s.fair.limit = 0
				}
				s.adm.queuedTokens -= meta.Cost.TotalTokens
				if s.adm.queuedTokens < 0 {
					s.adm.queuedTokens = 0
				}
				s.adm.reservedKV -= meta.Cost.KVBytes
				if s.adm.reservedKV < 0 {
					s.adm.reservedKV = 0
				}
				s.adm.reservedMem -= meta.Cost.MemoryBytes
				if s.adm.reservedMem < 0 {
					s.adm.reservedMem = 0
				}
				if quotaRes != nil {
					quotaRes.Release()
				}
				s.stats.RequestsRejected++
				s.mu.Unlock()
				return nil, err
			}
			if queueLimit == 0 {
				s.fair.limit = 0
			}
			if idemKey != "" {
				if s.inflight == nil {
					s.inflight = map[string][]chan *Result{}
				}
				s.inflight[idemKey] = append(s.inflight[idemKey], req.result)
			}
			s.cond.Signal()
			s.mu.Unlock()
			return req.result, nil
		}
		// wait for space
		if maxWait <= 0 {
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler queue full", errs.ErrResourceExhausted)
		}
		if err := ctx.Err(); err != nil {
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, err
		}
		if !meta.Deadline.IsZero() && time.Now().After(meta.Deadline) {
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler queue wait exceeded", errs.ErrResourceExhausted)
		}
		if !s.waitForSpaceLocked(ctx, remaining) {
			if err := ctx.Err(); err != nil {
				s.stats.RequestsRejected++
				s.mu.Unlock()
				return nil, err
			}
			if s.status != SessionStatusRunning {
				s.stats.RequestsRejected++
				s.mu.Unlock()
				return nil, fmt.Errorf("%w: scheduler stopping", errs.ErrInvalidState)
			}
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler queue wait exceeded", errs.ErrResourceExhausted)
		}
	}
}
