package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

func (req RouteRequest) queueKey() string {
	if strings.TrimSpace(req.QueueKey) != "" {
		return req.QueueKey
	}
	if tenant := strings.TrimSpace(req.TenantID); tenant != "" {
		// Antrean fair dipartisi per tenant agar satu tenant yang
		// berisik tidak menempati seluruh antrean default.
		return "tenant:" + tenant
	}
	return "default"
}

// RouteResult adalah hasil eksekusi ter-routing.
type RouteResult struct {
	Text     string
	Vectors  [][]float64
	Usage    Usage
	WorkerID string
	Local    bool
	Attempts int
}

type idemEntry struct {
	done   chan struct{}
	stream bool
	result RouteResult
	err    error
}

// Router adalah lapisan routing+penjadwalan gateway di atas Directory
// dan backend lokal. Satu goroutine dispatcher memiliki antrean;
// Execute aman dipanggil bersamaan. Stop wajib dipanggil aplikasi saat
// shutdown (executor lokal/router lain membutuhkan Stop eksplisit).
type Router struct {
	cfg    RouterConfig
	tracer *observability.Tracer

	mu      sync.Mutex
	notify  chan struct{}
	stopCh  chan struct{}
	stopped bool
	pending []*job
	rrKeys  []string
	lastKey string
	nextSeq uint64
	now     func() time.Time

	affinity      map[string]affinityRecord
	affinityOrder []string
	locals        map[string]*workerState
	workers       map[string]*workerState
	running       map[*job]context.CancelFunc
	wg            sync.WaitGroup
	dispDone      chan struct{}

	idemMu  sync.Mutex
	idem    map[string]*idemEntry
	idemOrd []string

	batchMu  sync.Mutex
	batchers map[string]*EmbedBatcher

	submitted atomic.Int64
	completed atomic.Int64
	failed    atomic.Int64

	// Keputusan routing (hanya di bawah mu).
	picksLocal    int64
	picksWorker   int64
	picksAffinity int64
}

type workerState struct {
	desc     CapabilityDescriptor
	executor WorkerExecutor
	local    bool
	active   int
	reserved int64
	peak     int

	// Agregat metrik (hanya diakses di bawah Router.mu).
	completed       int64
	failed          int64
	tokens          int64
	execNanos       int64
	firstTokenNanos int64
	firstTokenCount int64
	queueWaitNanos  int64
	queueWaitCount  int64
}

func (w *workerState) maxConcurrent() int {
	if w.desc.MaxConcurrent > 0 {
		return w.desc.MaxConcurrent
	}
	return 4
}

type job struct {
	req     RouteRequest
	ctx     context.Context
	cancel  context.CancelFunc
	done    chan error
	result  RouteResult
	seq     uint64
	key     string
	attempt int

	cand       *candidate
	failedFrom map[string]bool
	emitted    bool

	enqueuedAt    time.Time
	queueWait     time.Duration
	execStart     time.Time
	firstDeltaAt  time.Time
	hasFirstDelta bool
}

type candidate struct {
	workerID string
	desc     CapabilityDescriptor
	state    *workerState
	executor WorkerExecutor
	local    bool
}

// NewRouter membuat router dan memulai goroutine dispatcher-nya.
func NewRouter(cfg RouterConfig) (*Router, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	r := &Router{
		cfg:      cfg,
		tracer:   cfg.Tracer,
		notify:   make(chan struct{}),
		stopCh:   make(chan struct{}),
		locals:   map[string]*workerState{},
		workers:  map[string]*workerState{},
		running:  map[*job]context.CancelFunc{},
		dispDone: make(chan struct{}),
		idem:     map[string]*idemEntry{},
		batchers: map[string]*EmbedBatcher{},
		now:      now,
		affinity: map[string]affinityRecord{},
	}
	for id, lb := range cfg.Local {
		r.locals[id] = r.newLocalState(id, lb)
	}
	go r.dispatchLoop()
	return r, nil
}

func (r *Router) newLocalState(modelID string, lb LocalBackend) *workerState {
	platform := lb.Platform
	if platform == "" {
		platform = localPlatform()
	}
	quant := lb.Quantization
	desc := CapabilityDescriptor{
		SchemaVersion: CapabilitySchemaVersion,
		WorkerID:      "local",
		ModelID:       modelID,
		ModelRevision: "local",
		Architecture:  "local",
		Tokenizer:     "local",
		Quantization:  quant,
		ContextLimit:  lb.ContextLimit,
		Platform:      platform,
		MemoryBytes:   lb.MemoryBytes,
		MaxConcurrent: lb.maxConcurrent(),
		Tasks:         lb.tasks(),
	}
	return &workerState{
		desc: desc, local: true,
		executor: LocalWorkerExecutor{ChatModel: lb.Chat, EmbedModel: lb.Embed},
	}
}

func localPlatform() string { return runtime.GOOS + "/" + runtime.GOARCH }

// RouterStats adalah snapshot counter router.
type RouterStats struct {
	Submitted int64 `json:"submitted"`
	Completed int64 `json:"completed"`
	Failed    int64 `json:"failed"`
	Pending   int64 `json:"pending"`
}

// Stats mengembalikan counter router saat ini.
func (r *Router) Stats() RouterStats {
	r.mu.Lock()
	pending := int64(len(r.pending))
	r.mu.Unlock()
	return RouterStats{
		Submitted: r.submitted.Load(),
		Completed: r.completed.Load(),
		Failed:    r.failed.Load(),
		Pending:   pending,
	}
}

// gatewaySpanCategory memetakan sentinel khas gateway ke taksonomi
// observability tertutup. None berarti turunkan dari Classify inti
// (misalnya ErrQueueFull yang sudah membungkus ErrResourceExhausted).
func gatewaySpanCategory(err error) observability.ErrorCategory {
	switch {
	case err == nil:
		return observability.ErrorCategoryNone
	case errors.Is(err, ErrWorkerUnavailable), errors.Is(err, ErrNoEligibleWorker), errors.Is(err, ErrRouterStopped):
		return observability.ErrorCategoryUnavailable
	case errors.Is(err, ErrDuplicateRequest):
		return observability.ErrorCategoryConflict
	case errors.Is(err, ErrWorkerUnauthorized), errors.Is(err, ErrClientUnauthorized), errors.Is(err, ErrCapabilityRejected):
		return observability.ErrorCategoryUnauthorized
	default:
		return observability.ErrorCategoryNone
	}
}

// Execute menjalankan satu request melalui admission, antrean fair,
// routing, dan eksekusi dengan retry sesuai kebijakan. ctx pemanggil
// membatalkan job baik saat menunggu di antrean maupun berjalan.
func (r *Router) Execute(ctx context.Context, req RouteRequest) (result RouteResult, err error) {
	if ctx == nil {
		return RouteResult{}, errs.ErrInvalidArgument
	}
	if r.tracer != nil {
		var span *observability.Span
		ctx, span = r.tracer.Start(ctx, observability.StageGatewayRoute)
		defer func() { span.EndWithCategory(err, gatewaySpanCategory(err)) }()
	}
	if err := ctx.Err(); err != nil {
		return RouteResult{}, err
	}
	if err := req.validate(); err != nil {
		return RouteResult{}, err
	}
	stream := req.Task == TaskChat && req.Emit != nil

	if req.IdempotencyKey != "" {
		return r.executeIdempotent(ctx, req, stream)
	}
	return r.executeOnce(ctx, req)
}

func idemPayload(req RouteRequest) string {
	// Setiap field diberi prefix panjang agar daftar input dan prompt
	// tidak dapat bertabrakan lintas batas (input boleh memuat NUL).
	h := sha256.New()
	var lenBuf [8]byte
	writeField := func(field string) {
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(field)))
		_, _ = h.Write(lenBuf[:])
		_, _ = io.WriteString(h, field)
	}
	for _, input := range req.Inputs {
		writeField(input)
	}
	writeField(req.Prompt)
	return hex.EncodeToString(h.Sum(nil))
}

func (r *Router) executeIdempotent(ctx context.Context, req RouteRequest, stream bool) (RouteResult, error) {
	// Kunci mencakup setiap field request yang mengubah routing atau
	// hasil (sesi, platform, kuantisasi, operator wajib, batas konteks);
	// tanpa itu, retry dengan kunci sama tetapi kendala berbeda akan
	// mengembalikan hasil cache dari request ber-kendala lain.
	var keyBuilder strings.Builder
	writeKeyField := func(field string) {
		fmt.Fprintf(&keyBuilder, "%d:%s\x00", len(field), field)
	}
	writeKeyField(req.TenantID)
	writeKeyField(req.ModelID)
	writeKeyField(string(req.Task))
	writeKeyField(req.IdempotencyKey)
	writeKeyField(req.SessionID)
	writeKeyField(req.Platform)
	writeKeyField(req.Quantization)
	writeKeyField(fmt.Sprint(req.MinContextLimit))
	for _, op := range req.RequiredOperators {
		writeKeyField(op)
	}
	writeKeyField(idemPayload(req))
	writeKeyField(fmt.Sprint(req.MaxTokens))
	key := keyBuilder.String()

	r.idemMu.Lock()
	if entry, ok := r.idem[key]; ok {
		if stream || entry.stream {
			r.idemMu.Unlock()
			return RouteResult{}, fmt.Errorf("%w: stream idempotency keys are single-use", ErrDuplicateRequest)
		}
		done := entry.done
		r.idemMu.Unlock()
		select {
		case <-done:
			if entry.err != nil {
				return RouteResult{}, entry.err
			}
			return cloneResult(entry.result), nil
		case <-ctx.Done():
			return RouteResult{}, ctx.Err()
		}
	}
	entry := &idemEntry{done: make(chan struct{}), stream: stream}
	r.idem[key] = entry
	r.idemOrd = append(r.idemOrd, key)
	r.idemMu.Unlock()

	result, err := r.executeOnce(ctx, req)
	entry.result, entry.err = result, err
	r.idemMu.Lock()
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		// Error cancellation/deadline milik pemanggil ini bukan hasil
		// final request: jangan cache sebagai hasil permanen kunci,
		// agar retry dengan kunci yang sama mengeksekusi ulang.
		// Penunggu yang sudah terikat entri ini tetap menerima error
		// yang sama lewat channel done.
		delete(r.idem, key)
		for i, existing := range r.idemOrd {
			if existing == key {
				r.idemOrd = append(r.idemOrd[:i], r.idemOrd[i+1:]...)
				break
			}
		}
	}
	close(entry.done)
	r.evictIdemLocked()
	r.idemMu.Unlock()
	if err != nil {
		return RouteResult{}, err
	}
	return cloneResult(result), nil
}

func (r *Router) evictIdemLocked() {
	for len(r.idem) > r.cfg.IdempotencyCacheSize && len(r.idemOrd) > 0 {
		oldest := r.idemOrd[0]
		r.idemOrd = r.idemOrd[1:]
		entry, ok := r.idem[oldest]
		if !ok {
			continue
		}
		select {
		case <-entry.done:
			delete(r.idem, oldest)
		default:
			// Jangan evict entri yang masih berjalan; ia kembali
			// dipertimbangkan pada penyelesaian berikutnya.
			r.idemOrd = append(r.idemOrd, oldest)
			return
		}
	}
}

func cloneResult(res RouteResult) RouteResult {
	if res.Vectors != nil {
		vectors := make([][]float64, len(res.Vectors))
		for i, vec := range res.Vectors {
			vectors[i] = append([]float64(nil), vec...)
		}
		res.Vectors = vectors
	}
	return res
}
