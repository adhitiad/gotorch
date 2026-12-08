package inference

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SchedulerConfig mengatur request scheduler bounded.
type SchedulerConfig struct {
	Workers   int
	QueueSize int
	MaxWait   time.Duration
}

func (c SchedulerConfig) Validate() error {
	if c.Workers < 1 {
		return fmt.Errorf("%w: Workers must be positive", errs.ErrInvalidArgument)
	}
	if c.QueueSize < 0 {
		return fmt.Errorf("%w: QueueSize must not be negative", errs.ErrInvalidArgument)
	}
	if c.MaxWait < 0 {
		return fmt.Errorf("%w: MaxWait must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

type scheduledRequest struct {
	ctx    context.Context
	id     int64
	input  any
	meta   RequestMeta
	result chan *Result
}

// RequestScheduler adalah scheduler bounded dengan admission control dan fair queue.
type RequestScheduler struct {
	mu          sync.Mutex
	cond        *sync.Cond
	cfg         SchedulerConfig
	admission   AdmissionConfig
	fairCfg     FairnessConfig
	batchCfg    ContinuousBatchConfig
	batchKeyFn  func(RequestMeta) CompatibilityKey
	adm         admissionState
	infer       InferFunc
	fair        *FairQueue
	status      SessionStatus
	wg          sync.WaitGroup
	stopping    chan struct{}
	done        chan struct{}
	nextID      atomic.Int64
	stats       SessionStats
	classActive map[RequestClass]int
	inflight    map[string][]chan *Result
	completed   map[string]*Result
}

func NewRequestScheduler(cfg SchedulerConfig, infer InferFunc) (*RequestScheduler, error) {
	return NewRequestSchedulerWithAdmission(cfg, AdmissionConfig{}, infer)
}
func NewRequestSchedulerWithAdmission(cfg SchedulerConfig, adm AdmissionConfig, infer InferFunc) (*RequestScheduler, error) {
	return NewRequestSchedulerFull(cfg, adm, FairnessConfig{}, infer)
}
func NewRequestSchedulerFull(cfg SchedulerConfig, adm AdmissionConfig, fair FairnessConfig, infer InferFunc) (*RequestScheduler, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if err := adm.Validate(); err != nil {
		return nil, err
	}
	if infer == nil {
		return nil, fmt.Errorf("%w: infer function is required", errs.ErrInvalidArgument)
	}
	if err := fair.Validate(); err != nil {
		return nil, err
	}
	if adm.MaxQueue == 0 {
		adm.MaxQueue = cfg.QueueSize
	}
	if adm.DefaultQueueWait == 0 {
		adm.DefaultQueueWait = cfg.MaxWait
	}
	_ = fair
	s := &RequestScheduler{cfg: cfg, admission: adm, fairCfg: fair, infer: infer, fair: NewFairQueue(adm.MaxQueue), status: SessionStatusNew, stopping: make(chan struct{}), done: make(chan struct{}), classActive: map[RequestClass]int{}, inflight: map[string][]chan *Result{}, completed: map[string]*Result{}}
	s.cond = sync.NewCond(&s.mu)
	return s, nil
}

func (s *RequestScheduler) EnableContinuousBatching(cfg ContinuousBatchConfig, keyFn func(RequestMeta) CompatibilityKey) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	s.batchCfg = cfg
	s.batchKeyFn = keyFn
	s.mu.Unlock()
	return nil
}

func (s *RequestScheduler) Start(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: scheduler cannot start from %s", errs.ErrInvalidState, s.status)
	}
	s.status = SessionStatusRunning
	for i := 0; i < s.cfg.Workers; i++ {
		s.wg.Add(1)
		go s.worker()
	}
	return nil
}

func (s *RequestScheduler) worker() {
	defer s.wg.Done()
	for {
		s.mu.Lock()
		for s.fair.Len() == 0 && s.status == SessionStatusRunning {
			s.cond.Wait()
		}
		if s.status != SessionStatusRunning && s.fair.Len() == 0 {
			s.mu.Unlock()
			return
		}
		req, ok := s.fair.Pop(time.Now())
		if !ok {
			s.mu.Unlock()
			continue
		}
		batch := []scheduledRequest{req}
		if s.batchCfg.Enabled && s.batchKeyFn != nil {
			limit := s.batchCfg.MaxBatchSize
			if limit <= 0 {
				limit = 8
			}
			for len(batch) < limit {
				next, ok2 := s.fair.Pop(time.Now())
				if !ok2 {
					break
				}
				if CompatibleForBatch(s.batchKeyFn(batch[0].meta), s.batchKeyFn(next.meta)) {
					tok := 0
					for _, b := range batch {
						tok += b.meta.Cost.TotalTokens
					}
					if s.batchCfg.MaxBatchTokens > 0 && tok+next.meta.Cost.TotalTokens > s.batchCfg.MaxBatchTokens {
						if err := s.fair.Push(next, time.Now()); err != nil {
							// gagal kembalikan ke antrean: selesaikan sebagai error agar tidak bocor.
							s.adm.queuedTokens -= next.meta.Cost.TotalTokens
							if s.adm.queuedTokens < 0 {
								s.adm.queuedTokens = 0
							}
							s.adm.reservedKV -= next.meta.Cost.KVBytes
							if s.adm.reservedKV < 0 {
								s.adm.reservedKV = 0
							}
							s.adm.reservedMem -= next.meta.Cost.MemoryBytes
							if s.adm.reservedMem < 0 {
								s.adm.reservedMem = 0
							}
							s.stats.RequestsFailed++
							select {
							case next.result <- &Result{ID: next.id, Err: err}:
							default:
							}
						}
						break
					}
					batch = append(batch, next)
				} else {
					if err := s.fair.Push(next, time.Now()); err != nil {
						s.adm.queuedTokens -= next.meta.Cost.TotalTokens
						if s.adm.queuedTokens < 0 {
							s.adm.queuedTokens = 0
						}
						s.adm.reservedKV -= next.meta.Cost.KVBytes
						if s.adm.reservedKV < 0 {
							s.adm.reservedKV = 0
						}
						s.adm.reservedMem -= next.meta.Cost.MemoryBytes
						if s.adm.reservedMem < 0 {
							s.adm.reservedMem = 0
						}
						s.stats.RequestsFailed++
						select {
						case next.result <- &Result{ID: next.id, Err: err}:
						default:
						}
					}
					break
				}
			}
		}
		for i := range batch {
			s.stats.ActiveRequests++
			s.adm.activeRequests++
			if s.classActive == nil {
				s.classActive = map[RequestClass]int{}
			}
			s.classActive[batch[i].meta.Class]++
			s.adm.queuedTokens -= batch[i].meta.Cost.TotalTokens
			if s.adm.queuedTokens < 0 {
				s.adm.queuedTokens = 0
			}
			s.adm.activeTokens += batch[i].meta.Cost.TotalTokens
		}
		s.mu.Unlock()
		for i := range batch {
			s.run(batch[i])
		}
	}
}

func (s *RequestScheduler) run(req scheduledRequest) {
	finish := func(res *Result) {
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
		if req.meta.IdempotencyKey != "" {
			if s.completed == nil {
				s.completed = map[string]*Result{}
			}
			s.completed[req.meta.IdempotencyKey] = res
			delete(s.inflight, req.meta.IdempotencyKey)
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
		hasSpace := s.fair.Len() < queueLimit || (queueLimit == 0 && s.fair.Len() == 0 && s.adm.activeRequests < s.cfg.Workers)
		if err := s.admit(meta, s.fair.Len(), maxWait); err != nil {
			if !(hasSpace == false && maxWait > 0 && errors.Is(err, errs.ErrResourceExhausted)) {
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
			if meta.IdempotencyKey != "" {
				if r, ok := s.completed[meta.IdempotencyKey]; ok && r != nil {
					ch := make(chan *Result, 1)
					ch <- r
					s.mu.Unlock()
					return ch, nil
				}
				if waiters, ok := s.inflight[meta.IdempotencyKey]; ok && len(waiters) > 0 {
					dup := make(chan *Result, 1)
					s.inflight[meta.IdempotencyKey] = append(waiters, dup)
					s.mu.Unlock()
					return dup, nil
				}
			}
			id := s.nextID.Add(1)
			s.stats.RequestsSubmitted++
			s.adm.queuedTokens += meta.Cost.TotalTokens
			s.adm.reservedKV += meta.Cost.KVBytes
			s.adm.reservedMem += meta.Cost.MemoryBytes
			req := scheduledRequest{ctx: ctx, id: id, input: input, meta: meta, result: make(chan *Result, 1)}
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
				s.stats.RequestsRejected++
				s.mu.Unlock()
				return nil, err
			}
			if queueLimit == 0 {
				s.fair.limit = 0
			}
			if meta.IdempotencyKey != "" {
				if s.inflight == nil {
					s.inflight = map[string][]chan *Result{}
				}
				s.inflight[meta.IdempotencyKey] = append(s.inflight[meta.IdempotencyKey], req.result)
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
	return ctx.Err() == nil && s.status == SessionStatusRunning && time.Now().Before(time.Now().Add(time.Millisecond)) // always true; loop rechecks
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
	for {
		req, ok := s.fair.Pop(time.Now())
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
		case req.result <- &Result{ID: req.id, Err: fmt.Errorf("%w: scheduler stopping", errs.ErrInvalidState)}:
		default:
		}
	}
	s.cond.Broadcast()
	s.mu.Unlock()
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
