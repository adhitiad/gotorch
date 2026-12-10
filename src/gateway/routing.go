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

// Error sentinel routing.
var (
	// ErrNoEligibleWorker berarti tidak ada kandidat (lokal/worker) yang memenuhi syarat request.
	ErrNoEligibleWorker = errors.New("gotorch: gateway no eligible worker")
	// ErrQueueFull berarti antrean admission penuh (membungkus errs.ErrResourceExhausted).
	ErrQueueFull = errors.New("gotorch: gateway queue full")
	// ErrDuplicateRequest berarti kunci idempotency stream dipakai ulang.
	ErrDuplicateRequest = errors.New("gotorch: gateway duplicate request")
	// ErrRouterStopped berarti router sedang/stopped dan tidak menerima job baru.
	ErrRouterStopped = errors.New("gotorch: gateway router stopped")
)

// RoutingPolicy memilih asal eksekusi.
type RoutingPolicy string

const (
	// PolicyLocalFirst menjalankan di lokal bila slot bebas, lalu worker tereligible.
	PolicyLocalFirst RoutingPolicy = "local_first"
	// PolicyLocalOnly tidak pernah memakai worker terdaftar.
	PolicyLocalOnly RoutingPolicy = "local_only"
	// PolicyWorkersOnly tidak pernah memakai lokal (routing remote eksplisit).
	PolicyWorkersOnly RoutingPolicy = "workers_only"
	// PolicyLeastLoaded memilih rasio beban terendah di antara lokal dan worker.
	PolicyLeastLoaded RoutingPolicy = "least_loaded"
)

func (p RoutingPolicy) Validate() error {
	switch p {
	case "", PolicyLocalFirst, PolicyLocalOnly, PolicyWorkersOnly, PolicyLeastLoaded:
		return nil
	default:
		return fmt.Errorf("%w: unknown routing policy %q", errs.ErrInvalidArgument, p)
	}
}

// WorkerExecutor mengeksekusi request pada satu worker terdaftar.
// Implementasi remote (transport antar-proses) dipasok aplikasi; paket
// ini tidak memiliki protokol worker. Descriptor adalah kapabilitas
// tervalidasi dari direktori untuk worker tersebut.
type WorkerExecutor interface {
	// Chat/ChatStream menerima sessionID afinita (boleh kosong): executor
	// remote boleh memakainya sebagai kunci state sesi/KV sisi worker.
	// Executor lokal stateless mengabaikannya.
	Chat(ctx context.Context, desc CapabilityDescriptor, prompt string, maxTokens int, sessionID string) (string, Usage, error)
	ChatStream(ctx context.Context, desc CapabilityDescriptor, prompt string, maxTokens int, sessionID string, emit func(delta string) error) (Usage, error)
	Embed(ctx context.Context, desc CapabilityDescriptor, inputs []string) ([][]float64, error)
}

// LocalWorkerExecutor menyesuaikan ChatBackend/EmbedBackend proses ini
// menjadi WorkerExecutor (descriptor diabaikan).
type LocalWorkerExecutor struct {
	ChatModel  ChatBackend
	EmbedModel EmbedBackend
}

// Chat menjalankan backend chat lokal.
func (e LocalWorkerExecutor) Chat(ctx context.Context, _ CapabilityDescriptor, prompt string, maxTokens int, _ string) (string, Usage, error) {
	if e.ChatModel == nil {
		return "", Usage{}, fmt.Errorf("%w: local chat backend is nil", errs.ErrUnsupportedOperation)
	}
	return e.ChatModel.Generate(ctx, prompt, maxTokens)
}

// ChatStream menjalankan backend chat lokal secara streaming.
func (e LocalWorkerExecutor) ChatStream(ctx context.Context, _ CapabilityDescriptor, prompt string, maxTokens int, _ string, emit func(delta string) error) (Usage, error) {
	if e.ChatModel == nil {
		return Usage{}, fmt.Errorf("%w: local chat backend is nil", errs.ErrUnsupportedOperation)
	}
	return e.ChatModel.GenerateStream(ctx, prompt, maxTokens, emit)
}

// Embed menjalankan backend embed lokal.
func (e LocalWorkerExecutor) Embed(ctx context.Context, _ CapabilityDescriptor, inputs []string) ([][]float64, error) {
	if e.EmbedModel == nil {
		return nil, fmt.Errorf("%w: local embed backend is nil", errs.ErrUnsupportedOperation)
	}
	return e.EmbedModel.Embed(ctx, inputs)
}

// LocalBackend mendeskripsikan backend in-process milik Router.
// MaxConcurrent nol berarti 4. MemoryBytes nol berarti tanpa batas memori
// lokal. Platform kosong berarti runtime GOOS/GOARCH proses ini.
// Quantization kosong berarti tidak dinyatakan (hanya cocok dengan
// request tanpa syarat kuantisasi).
type LocalBackend struct {
	Chat          ChatBackend
	Embed         EmbedBackend
	ContextLimit  int
	Quantization  string
	Platform      string
	MaxConcurrent int
	MemoryBytes   int64
}

func (lb LocalBackend) validate(id string) error {
	if lb.Chat == nil && lb.Embed == nil {
		return fmt.Errorf("%w: local backend %q has no backend", errs.ErrInvalidArgument, id)
	}
	if lb.ContextLimit < 0 || lb.MaxConcurrent < 0 || lb.MemoryBytes < 0 {
		return fmt.Errorf("%w: local backend %q limits must be non-negative", errs.ErrInvalidArgument, id)
	}
	if lb.Quantization != "" && !validToken(lb.Quantization, 64) {
		return fmt.Errorf("%w: local backend %q invalid quantization", errs.ErrInvalidArgument, id)
	}
	if lb.Platform != "" && !validPlatform(lb.Platform) {
		return fmt.Errorf("%w: local backend %q invalid platform", errs.ErrInvalidArgument, id)
	}
	return nil
}

func (lb LocalBackend) tasks() []Task {
	var out []Task
	if lb.Chat != nil {
		out = append(out, TaskChat)
	}
	if lb.Embed != nil {
		out = append(out, TaskEmbeddings)
	}
	return out
}

func (lb LocalBackend) maxConcurrent() int {
	if lb.MaxConcurrent <= 0 {
		return 4
	}
	return lb.MaxConcurrent
}

// RouterConfig mengontrol router. Nol pada field numerik berarti default
// yang dinyatakan di withDefaults.
type RouterConfig struct {
	Policy    RoutingPolicy
	Directory *Directory
	// Executors memetakan WorkerID direktori ke executor proses ini.
	Executors map[string]WorkerExecutor
	// Local memetakan ModelID ke backend lokal router.
	Local map[string]LocalBackend
	// MaxQueue adalah total job menunggu dalam antrean (default 128).
	MaxQueue int
	// MaxPerKey membatasi job menunggu per kunci antrean (default: MaxQueue).
	MaxPerKey int
	// MaxAttempts adalah total percobaan termasuk pertama untuk request
	// yang boleh di-retry (default 1 = tanpa retry).
	MaxAttempts int
	// IdempotencyCacheSize membatasi entri idempotency selesai yang disimpan (default 1024).
	IdempotencyCacheSize int
	// EmbedBatching, bila diisi, mengaktifkan koalesensi request embed
	// satu-input konkuren per kandidat (lihat EmbedBatcher).
	EmbedBatching *BatcherConfig
	// StreamBufferItems/Bytes membatasi buffer relay stream worker→gateway.
	StreamBufferItems int
	StreamBufferBytes int64
	// AffinityTTL adalah masa berlaku afinita sesi (default 5 menit).
	AffinityTTL time.Duration
	// AffinityMaxEntries membatasi jumlah entri afinita (default 4096).
	AffinityMaxEntries int
	// Now adalah sumber waktu router (default time.Now).
	Now func() time.Time
	// Tracer, bila diisi, merekam span gateway.route per Execute.
	// Nil berarti tanpa span route (konteks trace yang masuk tetap
	// diteruskan ke executor).
	Tracer *observability.Tracer
}

func (c RouterConfig) withDefaults() RouterConfig {
	if c.Policy == "" {
		c.Policy = PolicyLocalFirst
	}
	if c.MaxQueue == 0 {
		c.MaxQueue = 128
	}
	if c.MaxPerKey == 0 {
		c.MaxPerKey = c.MaxQueue
	}
	if c.MaxAttempts == 0 {
		c.MaxAttempts = 1
	}
	if c.IdempotencyCacheSize == 0 {
		c.IdempotencyCacheSize = 1024
	}
	if c.StreamBufferItems == 0 {
		c.StreamBufferItems = 16
	}
	if c.StreamBufferBytes == 0 {
		c.StreamBufferBytes = 256 << 10
	}
	if c.AffinityTTL == 0 {
		c.AffinityTTL = 5 * time.Minute
	}
	if c.AffinityMaxEntries == 0 {
		c.AffinityMaxEntries = 4096
	}
	return c
}

func (c RouterConfig) Validate() error {
	c = c.withDefaults()
	if err := c.Policy.Validate(); err != nil {
		return err
	}
	if c.MaxQueue < 0 || c.MaxPerKey < 0 || c.MaxAttempts < 0 || c.IdempotencyCacheSize < 0 ||
		c.StreamBufferItems < 0 || c.StreamBufferBytes < 0 || c.AffinityTTL < 0 || c.AffinityMaxEntries < 0 {
		return fmt.Errorf("%w: router limits must be non-negative", errs.ErrInvalidArgument)
	}
	if c.StreamBufferItems > 1024 {
		return fmt.Errorf("%w: stream buffer items %d exceeds maximum 1024", errs.ErrInvalidArgument, c.StreamBufferItems)
	}
	if c.MaxPerKey > c.MaxQueue {
		return fmt.Errorf("%w: router max per key exceeds max queue", errs.ErrInvalidArgument)
	}
	if c.Policy != PolicyLocalOnly && c.Policy != PolicyLocalFirst && c.Directory == nil {
		return fmt.Errorf("%w: router policy %q requires a worker directory", errs.ErrInvalidArgument, c.Policy)
	}
	for id, lb := range c.Local {
		if !validModelID(id) {
			return fmt.Errorf("%w: invalid local model id %q", errs.ErrInvalidArgument, id)
		}
		if err := lb.validate(id); err != nil {
			return err
		}
	}
	for workerID, ex := range c.Executors {
		if !validModelID(workerID) {
			return fmt.Errorf("%w: invalid executor worker id %q", errs.ErrInvalidArgument, workerID)
		}
		if ex == nil {
			return fmt.Errorf("%w: executor for worker %q is nil", errs.ErrInvalidArgument, workerID)
		}
	}
	if c.EmbedBatching != nil {
		if err := c.EmbedBatching.Validate(); err != nil {
			return err
		}
		if len(c.Local) == 0 && len(c.Executors) == 0 {
			return fmt.Errorf("%w: embed batching requires at least one backend", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// RouteRequest adalah satu request ter-routing. Emit non-nil pada task
// chat berarti streaming; retry setelah delta pertama terkirim tidak
// pernah dilakukan.
type RouteRequest struct {
	ModelID   string
	Task      Task
	Prompt    string
	Inputs    []string
	MaxTokens int
	Emit      func(delta string) error

	// MemoryEstimate adalah estimasi byte tambahan request untuk
	// reservasi memori worker. Nol berarti dihitung dari payload:
	// chat = len(prompt) + maxTokens*128, embed = total byte input.
	MemoryEstimate int64

	Platform          string
	Quantization      string
	MinContextLimit   int
	RequiredOperators []string

	// QueueKey mengelompokkan job untuk antrean fair (kosong = "default").
	QueueKey string
	// IdempotencyKey, bila diisi, mengaktifkan dedup/retry-aman:
	// request non-stream duplikat bergabung ke job yang sama atau
	// mengembalikan hasil cache. Key stream bersifat single-use.
	IdempotencyKey string
	// SessionID, bila diisi, mengaktifkan afinita routing: request sesi
	// yang sama dipreferensikan ke worker yang terakhir berhasil
	// menjalankannya selama worker itu eligible. Tanpa jaminan migrasi
	// state bila worker pergi (lihat affinityRecord).
	SessionID string
	// TenantID menamespacekan afinita sesi, kunci idempotency, dan
	// kunci antrean fair per tenant (T22.4). Handler HTTP mengisinya
	// dari identitas klien terautentikasi; pemanggil library langsung
	// wajib mengisi dari principal terpercayanya sendiri. Nilai
	// kosong mempertahankan perilaku lokal tanpa tenant.
	TenantID string
	// AllowStreamRestart secara eksplisit mengizinkan stream yang gagal
	// setelah delta pertama dimulai ulang dari awal pada kandidat lain.
	// Tanpa ini, kegagalan stream setelah delta tidak pernah di-retry.
	AllowStreamRestart bool
}

func (req RouteRequest) validate() error {
	if !validModelID(req.ModelID) {
		return fmt.Errorf("%w: invalid route model id %q", errs.ErrInvalidArgument, req.ModelID)
	}
	if err := req.Task.Validate(); err != nil {
		return err
	}
	if req.MemoryEstimate < 0 || req.MinContextLimit < 0 {
		return fmt.Errorf("%w: route estimates must be non-negative", errs.ErrInvalidArgument)
	}
	if req.SessionID != "" && !validModelID(req.SessionID) {
		return fmt.Errorf("%w: invalid route session id", errs.ErrInvalidArgument)
	}
	if req.Platform != "" && !validPlatform(req.Platform) {
		return fmt.Errorf("%w: invalid route platform %q", errs.ErrInvalidArgument, req.Platform)
	}
	if req.Quantization != "" && !validToken(req.Quantization, 64) {
		return fmt.Errorf("%w: invalid route quantization %q", errs.ErrInvalidArgument, req.Quantization)
	}
	for _, op := range req.RequiredOperators {
		if !validToken(op, 128) {
			return fmt.Errorf("%w: invalid required operator %q", errs.ErrInvalidArgument, op)
		}
	}
	switch req.Task {
	case TaskChat:
		if strings.TrimSpace(req.Prompt) == "" {
			return fmt.Errorf("%w: chat prompt is required", errs.ErrInvalidArgument)
		}
		if req.MaxTokens < 1 {
			return fmt.Errorf("%w: chat max tokens must be positive", errs.ErrInvalidArgument)
		}
		if len(req.Inputs) > 0 {
			return fmt.Errorf("%w: chat request must not carry embed inputs", errs.ErrInvalidArgument)
		}
	case TaskEmbeddings:
		if req.Emit != nil {
			return fmt.Errorf("%w: embed request cannot stream", errs.ErrInvalidArgument)
		}
		if len(req.Inputs) == 0 {
			return fmt.Errorf("%w: embed inputs are required", errs.ErrInvalidArgument)
		}
		for _, in := range req.Inputs {
			if strings.TrimSpace(in) == "" {
				return fmt.Errorf("%w: embed input must not be empty", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}

func (req RouteRequest) memoryEstimate() int64 {
	if req.MemoryEstimate > 0 {
		return req.MemoryEstimate
	}
	switch req.Task {
	case TaskChat:
		return int64(len(req.Prompt)) + int64(req.MaxTokens)*128
	default:
		var total int64
		for _, in := range req.Inputs {
			total += int64(len(in))
		}
		return total
	}
}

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
	key := req.TenantID + "|" + req.ModelID + "|" + string(req.Task) + "|" + req.IdempotencyKey + "|" + idemPayload(req) + fmt.Sprint(req.MaxTokens)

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
