package inference

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SchedulerConfig mengatur request scheduler FIFO.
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
	result chan *Result
}

// RequestScheduler adalah scheduler FIFO bounded dengan admission control.
// Nilai nol tidak valid; gunakan NewRequestScheduler. RequestScheduler tidak
// boleh disalin setelah penggunaan pertama.
type RequestScheduler struct {
	mu       sync.Mutex
	cfg      SchedulerConfig
	infer    InferFunc
	queue    chan scheduledRequest
	status   SessionStatus
	wg       sync.WaitGroup
	stopping chan struct{}
	done     chan struct{}
	nextID   atomic.Int64
	stats    SessionStats
}

func NewRequestScheduler(cfg SchedulerConfig, infer InferFunc) (*RequestScheduler, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if infer == nil {
		return nil, fmt.Errorf("%w: infer function is required", errs.ErrInvalidArgument)
	}
	return &RequestScheduler{cfg: cfg, infer: infer, queue: make(chan scheduledRequest, cfg.QueueSize), status: SessionStatusNew, stopping: make(chan struct{}), done: make(chan struct{})}, nil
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
		select {
		case <-s.stopping:
			return
		case req, ok := <-s.queue:
			if !ok {
				return
			}
			s.run(req)
		}
	}
}

func (s *RequestScheduler) run(req scheduledRequest) {
	s.mu.Lock()
	s.stats.ActiveRequests++
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.stats.ActiveRequests--
		s.mu.Unlock()
	}()
	if err := req.ctx.Err(); err != nil {
		s.mu.Lock()
		s.stats.RequestsFailed++
		s.mu.Unlock()
		select {
		case req.result <- &Result{ID: req.id, Err: err}:
		default:
		}
		return
	}
	out, err := s.infer(req.ctx, req.input)
	s.mu.Lock()
	if err != nil {
		s.stats.RequestsFailed++
	} else {
		s.stats.RequestsCompleted++
	}
	s.mu.Unlock()
	select {
	case req.result <- &Result{ID: req.id, Data: out, Err: err}:
	default:
	}
}

func (s *RequestScheduler) Submit(ctx context.Context, input any) (<-chan *Result, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		state := s.status
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: scheduler is not running (%s)", errs.ErrInvalidState, state)
	}
	id := s.nextID.Add(1)
	s.stats.RequestsSubmitted++
	s.mu.Unlock()

	req := scheduledRequest{ctx: ctx, id: id, input: input, result: make(chan *Result, 1)}
	// Admission/backpressure: FIFO queue bounded.
	if s.cfg.MaxWait > 0 {
		timer := time.NewTimer(s.cfg.MaxWait)
		defer timer.Stop()
		select {
		case s.queue <- req:
			return req.result, nil
		case <-ctx.Done():
			s.mu.Lock()
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, ctx.Err()
		case <-timer.C:
			s.mu.Lock()
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler queue wait exceeded", errs.ErrResourceExhausted)
		case <-s.stopping:
			s.mu.Lock()
			s.stats.RequestsRejected++
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: scheduler stopping", errs.ErrInvalidState)
		}
	}
	select {
	case s.queue <- req:
		return req.result, nil
	default:
		s.mu.Lock()
		s.stats.RequestsRejected++
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: scheduler queue full", errs.ErrResourceExhausted)
	}
}

func (s *RequestScheduler) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		state := s.status
		s.mu.Unlock()
		return fmt.Errorf("%w: scheduler not running (%s)", errs.ErrInvalidState, state)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	s.mu.Unlock()
	s.wg.Wait()
	return nil
}

func (s *RequestScheduler) Close() error {
	s.mu.Lock()
	if s.status == SessionStatusClosed {
		s.mu.Unlock()
		<-s.done
		return nil
	}
	if s.status == SessionStatusRunning {
		s.status = SessionStatusStopped
		close(s.stopping)
	}
	s.status = SessionStatusClosed
	s.mu.Unlock()
	s.wg.Wait()
	select {
	case <-s.done:
	default:
		close(s.done)
	}
	return nil
}

func (s *RequestScheduler) Status() SessionStatus { s.mu.Lock(); defer s.mu.Unlock(); return s.status }
func (s *RequestScheduler) Stats() SessionStats   { s.mu.Lock(); defer s.mu.Unlock(); return s.stats }
