package inference

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quota"
)

// SchedulerConfig mengatur request scheduler bounded.
type SchedulerConfig struct {
	Workers   int
	QueueSize int
	MaxWait   time.Duration
	// CompletedCacheSize membatasi jumlah hasil idempotensi yang
	// disimpan untuk replay. Nol berarti default 1024; entri tertua
	// (FIFO) tereviktasi setelah batas terlampaui sehingga scheduler
	// yang hidup lama tidak menahan seluruh hasil selamanya.
	CompletedCacheSize int
}

const defaultCompletedCacheSize = 1024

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
	if c.CompletedCacheSize < 0 {
		return fmt.Errorf("%w: CompletedCacheSize must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

type scheduledRequest struct {
	ctx      context.Context
	id       int64
	input    any
	meta     RequestMeta
	result   chan *Result
	quotaRes *quota.Reservation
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
	// completedOrder adalah urutan FIFO penyimpanan completed untuk
	// eviksi berbatas (lihat storeCompletedLocked).
	completedOrder []string
	completedLimit int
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
	completedLimit := cfg.CompletedCacheSize
	if completedLimit <= 0 {
		completedLimit = defaultCompletedCacheSize
	}
	s := &RequestScheduler{cfg: cfg, admission: adm, fairCfg: fair, infer: infer, fair: NewFairQueue(adm.MaxQueue), status: SessionStatusNew, stopping: make(chan struct{}), done: make(chan struct{}), classActive: map[RequestClass]int{}, inflight: map[string][]chan *Result{}, completed: map[string]*Result{}, completedLimit: completedLimit}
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
		req, dropped, ok := s.fair.PopWithDropped(time.Now())
		s.dropExpiredLocked(dropped)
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
			tokenLimit := s.batchCfg.MaxBatchTokens
			if s.batchCfg.ChunkPrefillTokens > 0 && (tokenLimit <= 0 || s.batchCfg.ChunkPrefillTokens < tokenLimit) {
				tokenLimit = s.batchCfg.ChunkPrefillTokens
			}
			for len(batch) < limit {
				next, dropped, ok2 := s.fair.PopWithDropped(time.Now())
				s.dropExpiredLocked(dropped)
				if !ok2 {
					break
				}
				if CompatibleForBatch(s.batchKeyFn(batch[0].meta), s.batchKeyFn(next.meta)) {
					tok := 0
					for _, b := range batch {
						tok += b.meta.Cost.TotalTokens
					}
					if tokenLimit > 0 && tok+next.meta.Cost.TotalTokens > tokenLimit {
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
							if next.quotaRes != nil {
								next.quotaRes.Release()
							}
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
						if next.quotaRes != nil {
							next.quotaRes.Release()
						}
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
		executeConcurrent := s.batchCfg.ExecuteConcurrent
		s.mu.Unlock()
		if executeConcurrent && len(batch) > 1 {
			// Anggota batch kompatibel adalah stream independen; jalankan
			// bersamaan dengan pool worker terbatas (bukan goroutine per
			// request) agar MaxBatchSize besar tidak men-spawn goroutine
			// tanpa batas. Worker menunggu seluruh batch selesai sebelum
			// batch berikutnya.
			workers := batchConcurrency(len(batch))
			var next atomic.Int64
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for {
						idx := int(next.Add(1) - 1)
						if idx >= len(batch) {
							return
						}
						s.run(batch[idx])
					}
				}()
			}
			wg.Wait()
		} else {
			for i := range batch {
				s.run(batch[i])
			}
		}
	}
}

// batchConcurrency membatasi goroutine eksekusi batch konkuren dengan
// cadangan thread yang sama seperti loop paralel lain (2–4 thread untuk
// sistem/aplikasi lain), dan tidak pernah melebihi ukuran batch.
func batchConcurrency(batchLen int) int {
	procs := runtime.GOMAXPROCS(0)
	reserve := procs / 4
	if reserve < 2 {
		reserve = 2
	}
	if reserve > 4 {
		reserve = 4
	}
	if procs <= 2 {
		reserve = 1
	}
	workers := procs - reserve
	if workers < 1 {
		workers = 1
	}
	if workers > batchLen {
		workers = batchLen
	}
	return workers
}

// storeCompletedLocked menyimpan hasil completed dengan eviksi FIFO
// berbatas. Pemanggil memegang s.mu.
func (s *RequestScheduler) storeCompletedLocked(key string, res *Result) {
	if s.completed == nil {
		s.completed = map[string]*Result{}
	}
	if _, exists := s.completed[key]; !exists {
		s.completedOrder = append(s.completedOrder, key)
	}
	s.completed[key] = res
	for len(s.completed) > s.completedLimit && len(s.completedOrder) > 0 {
		oldest := s.completedOrder[0]
		s.completedOrder = s.completedOrder[1:]
		delete(s.completed, oldest)
	}
}

// dropExpiredLocked menyelesaikan request kedaluwarsa yang dibuang
// FairQueue.PopWithDropped: melepaskan accounting admission yang
// masih terpegang (request belum masuk batch, jadi queuedTokens
// belum berpindah ke activeTokens), reservasi kuota, dan waiter
// duplikat idempotensi, persis jalur finish untuk deadline. Pemanggil
// memegang s.mu.
func (s *RequestScheduler) dropExpiredLocked(dropped []scheduledRequest) {
	for _, req := range dropped {
		res := &Result{ID: req.id, Err: fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)}
		if req.quotaRes != nil {
			req.quotaRes.Release()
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
		if key := idempotencyScopeKey(req.meta); key != "" {
			s.storeCompletedLocked(key, res)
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
		select {
		case req.result <- res:
		default:
		}
	}
}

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
