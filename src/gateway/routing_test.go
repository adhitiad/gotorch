package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// fakeWorkerExec adalah WorkerExecutor test dengan gate dan kegagalan terprogram.
type fakeWorkerExec struct {
	started              chan string
	gate                 chan struct{}
	failChat             atomic.Int32
	failEmbed            atomic.Int32
	streamFailAfterDelta atomic.Bool

	mu           sync.Mutex
	chatCalls    int
	streamCalls  int
	embedCalls   int
	embedBatches [][]string
	prompts      []string
	sessions     []string
	sawCtxErr    atomic.Bool
}

func newFakeWorkerExec() *fakeWorkerExec {
	return &fakeWorkerExec{started: make(chan string, 64)}
}

func (f *fakeWorkerExec) signal(label string) {
	select {
	case f.started <- label:
	default:
	}
}

func (f *fakeWorkerExec) waitGate(ctx context.Context) error {
	if f.gate == nil {
		return nil
	}
	select {
	case <-f.gate:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (f *fakeWorkerExec) Chat(ctx context.Context, desc CapabilityDescriptor, prompt string, _ int, sessionID string) (string, Usage, error) {
	f.mu.Lock()
	f.chatCalls++
	f.prompts = append(f.prompts, prompt)
	f.sessions = append(f.sessions, sessionID)
	f.mu.Unlock()
	f.signal(prompt)
	if err := f.waitGate(ctx); err != nil {
		f.sawCtxErr.Store(true)
		return "", Usage{}, err
	}
	if f.failChat.Add(-1) >= 0 {
		return "", Usage{}, errors.New("worker chat gagal")
	}
	return "from-" + desc.WorkerID, Usage{PromptTokens: 1, CompletionTokens: 2}, nil
}

func (f *fakeWorkerExec) ChatStream(ctx context.Context, desc CapabilityDescriptor, prompt string, _ int, sessionID string, emit func(string) error) (Usage, error) {
	f.mu.Lock()
	f.streamCalls++
	f.sessions = append(f.sessions, sessionID)
	f.mu.Unlock()
	f.signal(prompt)
	if err := f.waitGate(ctx); err != nil {
		f.sawCtxErr.Store(true)
		return Usage{}, err
	}
	if f.streamFailAfterDelta.Load() {
		if err := emit("partial"); err != nil {
			return Usage{}, err
		}
		return Usage{}, errors.New("stream gagal di tengah")
	}
	if err := emit("ok"); err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: 1, CompletionTokens: 1}, nil
}

func (f *fakeWorkerExec) Embed(ctx context.Context, _ CapabilityDescriptor, inputs []string) ([][]float64, error) {
	f.mu.Lock()
	f.embedCalls++
	f.embedBatches = append(f.embedBatches, append([]string(nil), inputs...))
	f.mu.Unlock()
	f.signal("embed")
	if err := f.waitGate(ctx); err != nil {
		return nil, err
	}
	if f.failEmbed.Add(-1) >= 0 {
		return nil, errors.New("worker embed gagal")
	}
	out := make([][]float64, len(inputs))
	for i, in := range inputs {
		out[i] = []float64{float64(len(in))}
	}
	return out, nil
}

func (f *fakeWorkerExec) counts() (chat, stream, embed int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.chatCalls, f.streamCalls, f.embedCalls
}

func (f *fakeWorkerExec) batches() [][]string {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([][]string, len(f.embedBatches))
	copy(out, f.embedBatches)
	return out
}

// gateChat adalah ChatBackend lokal yang bisa diblokir gerbang.
type gateChat struct {
	started chan struct{}
	gate    chan struct{}
	calls   atomic.Int32
}

func (g *gateChat) Generate(ctx context.Context, _ string, _ int) (string, Usage, error) {
	g.calls.Add(1)
	select {
	case g.started <- struct{}{}:
	default:
	}
	if g.gate != nil {
		select {
		case <-g.gate:
		case <-ctx.Done():
			return "", Usage{}, ctx.Err()
		}
	}
	return "local-answer", Usage{PromptTokens: 1, CompletionTokens: 1}, nil
}

func (g *gateChat) GenerateStream(ctx context.Context, _ string, _ int, emit func(string) error) (Usage, error) {
	if _, _, err := g.Generate(ctx, "", 0); err != nil {
		return Usage{}, err
	}
	if err := emit("local"); err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: 1, CompletionTokens: 1}, nil
}

type routerFixture struct {
	router *Router
	dir    *Directory
	clock  *fakeClock
}

func newRouterFixture(t *testing.T, cfg RouterConfig) *routerFixture {
	t.Helper()
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	verifier := VerifierFunc(func(context.Context, CapabilityDescriptor) error { return nil })
	dir, err := NewDirectory(verifier, nil, DirectoryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	cfg.Directory = dir
	if cfg.Now == nil {
		cfg.Now = clock.Now
	}
	router, err := NewRouter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = router.Stop(ctx)
	})
	return &routerFixture{router: router, dir: dir, clock: clock}
}

func (fx *routerFixture) registerWorker(t *testing.T, workerID string, mutate func(*CapabilityDescriptor)) {
	t.Helper()
	d := goodDescriptor(workerID)
	if mutate != nil {
		mutate(&d)
	}
	if _, err := fx.dir.Register(context.Background(), "", d); err != nil {
		t.Fatal(err)
	}
	if err := fx.dir.MarkReady(context.Background(), "", workerID, d.ModelID); err != nil {
		t.Fatal(err)
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatalf("timeout menunggu %s", what)
}

func waitStarted(t *testing.T, ch <-chan string) string {
	t.Helper()
	select {
	case label := <-ch:
		return label
	case <-time.After(3 * time.Second):
		t.Fatal("timeout menunggu executor mulai")
		return ""
	}
}

func chatReq(prompt string) RouteRequest {
	return RouteRequest{ModelID: "demo-model", Task: TaskChat, Prompt: prompt, MaxTokens: 4}
}

func TestRouterLocalFirstPrefersLocalAndWorkersOnlySkips(t *testing.T) {
	// local_first: lokal menang bila slot bebas.
	local := &fakeChat{text: "local-answer", usage: Usage{PromptTokens: 1, CompletionTokens: 1}}
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyLocalFirst,
		Local:     map[string]LocalBackend{"demo-model": {Chat: local}},
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)
	res, err := fx.router.Execute(context.Background(), chatReq("hello"))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Local || res.Text != "local-answer" {
		t.Fatalf("res=%+v want local", res)
	}
	if chat, _, _ := worker.counts(); chat != 0 {
		t.Fatalf("worker terpakai padahal lokal bebas: %d", chat)
	}

	// workers_only: lokal tidak pernah dipakai.
	local2 := &fakeChat{text: "local-answer", usage: Usage{PromptTokens: 1, CompletionTokens: 1}}
	worker2 := newFakeWorkerExec()
	fx2 := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Local:     map[string]LocalBackend{"demo-model": {Chat: local2}},
		Executors: map[string]WorkerExecutor{"worker-1": worker2},
	})
	fx2.registerWorker(t, "worker-1", nil)
	res, err = fx2.router.Execute(context.Background(), chatReq("hello"))
	if err != nil {
		t.Fatal(err)
	}
	if res.Local || res.WorkerID != "worker-1" {
		t.Fatalf("res=%+v want worker-1", res)
	}
	if local2.prompt != "" {
		t.Fatalf("lokal terpakai pada workers_only: %q", local2.prompt)
	}
}

func TestRouterLocalSaturatedSpillsToWorker(t *testing.T) {
	local := &gateChat{started: make(chan struct{}, 1), gate: make(chan struct{})}
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyLocalFirst,
		Local:     map[string]LocalBackend{"demo-model": {Chat: local, MaxConcurrent: 1}},
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)

	done1 := make(chan error, 1)
	go func() {
		_, err := fx.router.Execute(context.Background(), chatReq("first"))
		done1 <- err
	}()
	select {
	case <-local.started:
	case <-time.After(3 * time.Second):
		t.Fatal("lokal tidak mulai")
	}
	res, err := fx.router.Execute(context.Background(), chatReq("second"))
	if err != nil {
		t.Fatal(err)
	}
	if res.Local || res.WorkerID != "worker-1" {
		t.Fatalf("res kedua=%+v want spill ke worker", res)
	}
	close(local.gate)
	if err := <-done1; err != nil {
		t.Fatal(err)
	}
}

func TestRouterNoEligibleQueueFullAndStats(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
		MaxQueue:  1,
	})
	// Belum ada worker terdaftar: langsung no-eligible, bukan antre.
	if _, err := fx.router.Execute(context.Background(), chatReq("x")); !errors.Is(err, ErrNoEligibleWorker) {
		t.Fatalf("err=%v want no eligible", err)
	}
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) { d.MaxConcurrent = 1 })

	done1 := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), chatReq("first")); done1 <- err }()
	waitStarted(t, worker.started)
	done2 := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), chatReq("second")); done2 <- err }()
	waitFor(t, "satu job antre", func() bool { return fx.router.Stats().Pending == 1 })

	// Antrean penuh: penolakan segera dengan kedua sentinel.
	if _, err := fx.router.Execute(context.Background(), chatReq("third")); !errors.Is(err, ErrQueueFull) || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("err=%v want queue full + resource exhausted", err)
	}
	stats := fx.router.Stats()
	if stats.Submitted != 2 || stats.Pending != 1 {
		t.Fatalf("stats=%+v", stats)
	}
	close(worker.gate)
	if err := <-done1; err != nil {
		t.Fatal(err)
	}
	if err := <-done2; err != nil {
		t.Fatal(err)
	}
	if stats := fx.router.Stats(); stats.Completed != 2 {
		t.Fatalf("completed=%+v", stats)
	}
}

func TestRouterFairRoundRobinBetweenKeys(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{}) // satu token per penyelesaian
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
		MaxQueue:  16,
	})
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) { d.MaxConcurrent = 1 })

	submit := func(key, prompt string) chan error {
		done := make(chan error, 1)
		go func() {
			_, err := fx.router.Execute(context.Background(), RouteRequest{
				ModelID: "demo-model", Task: TaskChat, Prompt: prompt, MaxTokens: 4, QueueKey: key,
			})
			done <- err
		}()
		return done
	}
	a1 := submit("key-a", "a1")
	if got := waitStarted(t, worker.started); got != "a1" {
		t.Fatalf("mulai=%q want a1", got)
	}
	a2 := submit("key-a", "a2")
	b1 := submit("key-b", "b1")
	waitFor(t, "dua job antre", func() bool { return fx.router.Stats().Pending == 2 })

	worker.gate <- struct{}{} // a1 selesai; berikutnya harus b1 (fair), bukan a2
	if got := waitStarted(t, worker.started); got != "b1" {
		t.Fatalf("mulai berikutnya=%q want b1 (fair)", got)
	}
	worker.gate <- struct{}{}
	if got := waitStarted(t, worker.started); got != "a2" {
		t.Fatalf("mulai berikutnya=%q want a2", got)
	}
	worker.gate <- struct{}{}
	for i, done := range []chan error{a1, a2, b1} {
		if err := <-done; err != nil {
			t.Fatalf("job %d: %v", i, err)
		}
	}
}

func TestRouterQueuedDeadlineExpires(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) { d.MaxConcurrent = 1 })

	done1 := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), chatReq("first")); done1 <- err }()
	waitStarted(t, worker.started)

	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	if _, err := fx.router.Execute(ctx, chatReq("queued")); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err=%v want deadline", err)
	}
	close(worker.gate)
	if err := <-done1; err != nil {
		t.Fatal(err)
	}
	if chat, _, _ := worker.counts(); chat != 1 {
		t.Fatalf("chat calls=%d want 1 (job kedaluwarsa tidak dieksekusi)", chat)
	}
}

func TestRouterRetryPolicies(t *testing.T) {
	build := func() (*routerFixture, *fakeWorkerExec, *fakeWorkerExec) {
		w1 := newFakeWorkerExec()
		w2 := newFakeWorkerExec()
		fx := newRouterFixture(t, RouterConfig{
			Policy:      PolicyWorkersOnly,
			Executors:   map[string]WorkerExecutor{"worker-1": w1, "worker-2": w2},
			MaxAttempts: 3,
		})
		fx.registerWorker(t, "worker-1", nil)
		fx.registerWorker(t, "worker-2", nil)
		return fx, w1, w2
	}

	t.Run("chat tanpa kunci tidak retry", func(t *testing.T) {
		fx, w1, w2 := build()
		w1.failChat.Store(10)
		w2.failChat.Store(10)
		_, err := fx.router.Execute(context.Background(), chatReq("x"))
		if err == nil {
			t.Fatal("harus gagal")
		}
		c1, _, _ := w1.counts()
		c2, _, _ := w2.counts()
		if c1+c2 != 1 {
			t.Fatalf("total attempts=%d want 1", c1+c2)
		}
	})

	t.Run("chat dengan kunci failover dan dedup", func(t *testing.T) {
		fx, w1, w2 := build()
		w1.failChat.Store(10)
		req := chatReq("x")
		req.IdempotencyKey = "key-1"
		res, err := fx.router.Execute(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		if res.WorkerID != "worker-2" || res.Attempts != 2 {
			t.Fatalf("res=%+v want worker-2 attempts=2", res)
		}
		c1, _, _ := w1.counts()
		_, _, _ = w2.counts()
		// Duplikat kunci+payload sama: hasil cache, tanpa eksekusi baru.
		res2, err := fx.router.Execute(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		if res2.WorkerID != "worker-2" {
			t.Fatalf("dedup res=%+v", res2)
		}
		after, _, _ := w1.counts()
		if after != c1 {
			t.Fatalf("dedup mengeksekusi ulang: w1 %d -> %d", c1, after)
		}
	})

	t.Run("embed retry tanpa kunci", func(t *testing.T) {
		fx, w1, w2 := build()
		w1.failEmbed.Store(10)
		res, err := fx.router.Execute(context.Background(), RouteRequest{
			ModelID: "demo-model", Task: TaskEmbeddings, Inputs: []string{"hello"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.WorkerID != "worker-2" || len(res.Vectors) != 1 {
			t.Fatalf("res=%+v", res)
		}
		_ = w2
	})

	t.Run("stream tidak retry setelah delta", func(t *testing.T) {
		fx, w1, w2 := build()
		w1.streamFailAfterDelta.Store(true)
		var deltas []string
		req := chatReq("x")
		req.IdempotencyKey = "stream-key"
		req.Emit = func(d string) error { deltas = append(deltas, d); return nil }
		if _, err := fx.router.Execute(context.Background(), req); err == nil {
			t.Fatal("stream harus gagal")
		}
		if len(deltas) != 1 || deltas[0] != "partial" {
			t.Fatalf("deltas=%v", deltas)
		}
		_, streams2, _ := w2.counts()
		if streams2 != 0 {
			t.Fatalf("w2 stream calls=%d want 0 (tidak ada retry pasca-delta)", streams2)
		}
	})
}

// Bug hunt: error cancellation pemanggil pertama tidak boleh
// ter-cache permanen di bawah kunci idempotensi — retry dengan kunci
// dan payload yang sama harus dieksekusi ulang, bukan menerima
// context.Canceled dari panggilan pertama selamanya.
func TestRouterIdempotentRetryAfterCallerCancel(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)

	req := chatReq("x")
	req.IdempotencyKey = "cancel-retry-key"

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := fx.router.Execute(ctx, req)
		errCh <- err
	}()
	waitStarted(t, worker.started)
	cancel()
	if err := <-errCh; !errors.Is(err, context.Canceled) {
		t.Fatalf("first call err=%v, want context.Canceled", err)
	}

	worker.gate = nil
	res, err := fx.router.Execute(context.Background(), req)
	if err != nil {
		t.Fatalf("retry after caller cancel must re-execute, got: %v", err)
	}
	if res.WorkerID != "worker-1" {
		t.Fatalf("retry res=%+v", res)
	}
	chatCalls, _, _ := worker.counts()
	if chatCalls != 2 {
		t.Fatalf("chatCalls=%d, want 2 (cancelled attempt + retry)", chatCalls)
	}
}

func TestRouterMemoryAndQuantizationEligibility(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) {
		d.MemoryBytes = 100
		d.Quantization = "q8_0"
	})
	ctx := context.Background()
	big := chatReq("x")
	big.MemoryEstimate = 200
	if _, err := fx.router.Execute(ctx, big); !errors.Is(err, ErrNoEligibleWorker) {
		t.Fatalf("memori berlebih err=%v want no eligible", err)
	}
	wrongQuant := chatReq("x")
	wrongQuant.Quantization = "f32"
	if _, err := fx.router.Execute(ctx, wrongQuant); !errors.Is(err, ErrNoEligibleWorker) {
		t.Fatalf("kuantisasi err=%v want no eligible", err)
	}
	rightQuant := chatReq("x")
	rightQuant.Quantization = "q8_0"
	rightQuant.MemoryEstimate = 50
	if _, err := fx.router.Execute(ctx, rightQuant); err != nil {
		t.Fatal(err)
	}
}

func TestRouterDrainExcludesAndStopCancels(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) { d.MaxConcurrent = 1 })

	running := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), chatReq("running")); running <- err }()
	waitStarted(t, worker.started)

	// Drain: request baru tidak eligible, yang berjalan tetap dilayani.
	if err := fx.dir.BeginDrain(context.Background(), "", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.router.Execute(context.Background(), chatReq("baru")); !errors.Is(err, ErrNoEligibleWorker) {
		t.Fatalf("err=%v want no eligible saat draining", err)
	}
	queuedReq := chatReq("queued")
	queued := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), queuedReq); queued <- err }()
	// Job queued di atas memakai kandidat draining? Tidak eligible ->
	// Execute menolak segera; pastikan tidak ada yang antre.
	select {
	case err := <-queued:
		if !errors.Is(err, ErrNoEligibleWorker) {
			t.Fatalf("queued err=%v want no eligible", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("request saat draining menggantung")
	}

	// Stop dengan deadline pendek: membatalkan job berjalan.
	stopCtx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	stopErr := fx.router.Stop(stopCtx)
	if !errors.Is(stopErr, context.DeadlineExceeded) {
		t.Fatalf("stop err=%v want deadline", stopErr)
	}
	if err := <-running; !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("running err=%v want cancelled", err)
	}
	if _, err := fx.router.Execute(context.Background(), chatReq("sesudah stop")); !errors.Is(err, ErrRouterStopped) {
		t.Fatalf("err=%v want router stopped", err)
	}
}

func TestRouterHTTPWorkersOnlyAndNoEligible503(t *testing.T) {
	worker := newFakeWorkerExec()
	local := &fakeChat{text: "local", usage: Usage{PromptTokens: 1, CompletionTokens: 1}}
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	srv, err := NewServer([]Model{
		{ID: "demo-model", Chat: local},
	}, Config{Router: fx.router})
	if err != nil {
		t.Fatal(err)
	}
	h := srv.Handler()
	// Tanpa worker terdaftar (direktori kosong): 503 terstruktur.
	rec := doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`, nil)
	if rec.Code != 503 || errorCode(t, rec) != "no_eligible_worker" {
		t.Fatalf("status=%d %s", rec.Code, rec.Body.String())
	}
	fx.registerWorker(t, "worker-1", nil)
	rec = doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`,
		map[string]string{"Idempotency-Key": "http-key-1"})
	if rec.Code != 200 {
		t.Fatalf("chat=%d %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "from-worker-1") {
		t.Fatalf("body=%s want dari worker", rec.Body.String())
	}
	if local.prompt != "" {
		t.Fatalf("lokal terpakai pada workers_only HTTP")
	}
	// Duplikat idempotent HTTP: executor tidak jalan ulang.
	chatBefore, _, _ := worker.counts()
	rec = doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`,
		map[string]string{"Idempotency-Key": "http-key-1"})
	if rec.Code != 200 {
		t.Fatalf("dup chat=%d %s", rec.Code, rec.Body.String())
	}
	chatAfter, _, _ := worker.counts()
	if chatAfter != chatBefore {
		t.Fatalf("dedup HTTP mengeksekusi ulang: %d -> %d", chatBefore, chatAfter)
	}
}

type recordingEmbedBackend struct {
	mu      sync.Mutex
	batches [][]string
}

func (r *recordingEmbedBackend) Embed(_ context.Context, inputs []string) ([][]float64, error) {
	r.mu.Lock()
	r.batches = append(r.batches, append([]string(nil), inputs...))
	r.mu.Unlock()
	out := make([][]float64, len(inputs))
	for i, in := range inputs {
		out[i] = []float64{float64(len(in))}
	}
	return out, nil
}

func (r *recordingEmbedBackend) recorded() [][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([][]string(nil), r.batches...)
}

func TestEmbedBatcherCoalescingWindowAndCancel(t *testing.T) {
	backend := &recordingEmbedBackend{}
	batcher, err := NewEmbedBatcher(backend, BatcherConfig{MaxBatchSize: 3, Window: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	// Tiga pemanggil konkuren, flush karena ukuran batch.
	var wg sync.WaitGroup
	results := make([][]float64, 3)
	errsSlot := make([]error, 3)
	inputs := []string{"a", "bb", "ccc"}
	for i, in := range inputs {
		wg.Add(1)
		go func(i int, in string) {
			defer wg.Done()
			results[i], errsSlot[i] = batcher.EmbedOne(context.Background(), in)
		}(i, in)
	}
	wg.Wait()
	for i := range inputs {
		if errsSlot[i] != nil {
			t.Fatal(errsSlot[i])
		}
		if len(results[i]) != 1 || results[i][0] != float64(len(inputs[i])) {
			t.Fatalf("hasil %d=%v untuk input %q", i, results[i], inputs[i])
		}
	}
	batches := backend.recorded()
	if len(batches) != 1 || len(batches[0]) != 3 {
		t.Fatalf("batches=%v want satu panggilan 3 input", batches)
	}

	// Jendela waktu memflush batch yang belum penuh.
	backend2 := &recordingEmbedBackend{}
	b2, err := NewEmbedBatcher(backend2, BatcherConfig{MaxBatchSize: 10, Window: 30 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	vec, err := b2.EmbedOne(context.Background(), "hello")
	if err != nil || len(vec) != 1 || vec[0] != 5 {
		t.Fatalf("vec=%v err=%v", vec, err)
	}
	if batches := backend2.recorded(); len(batches) != 1 || len(batches[0]) != 1 {
		t.Fatalf("batches window=%v", batches)
	}

	// Item yang ctx-nya batal saat antre tidak mencapai backend.
	backend3 := &recordingEmbedBackend{}
	b3, err := NewEmbedBatcher(backend3, BatcherConfig{MaxBatchSize: 2, Window: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancelled := make(chan error, 1)
	go func() {
		_, err := b3.EmbedOne(ctx, "dibatalkan-panjang")
		cancelled <- err
	}()
	waitFor(t, "item pertama antre", func() bool {
		b3.mu.Lock()
		defer b3.mu.Unlock()
		return len(b3.pending) == 1
	})
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err=%v", err)
	}
	var wg2 sync.WaitGroup
	for _, in := range []string{"x", "yy"} {
		wg2.Add(1)
		go func(in string) {
			defer wg2.Done()
			_, _ = b3.EmbedOne(context.Background(), in)
		}(in)
	}
	wg2.Wait()
	batches = backend3.recorded()
	if len(batches) != 1 || len(batches[0]) != 2 {
		t.Fatalf("batches setelah cancel=%v want satu batch 2 input baik", batches)
	}
	for _, in := range batches[0] {
		if in == "dibatalkan-panjang" {
			t.Fatal("input batal mencapai backend")
		}
	}
}

func TestRouterEmbedBatchingCoalescesWorkers(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:        PolicyWorkersOnly,
		Executors:     map[string]WorkerExecutor{"worker-1": worker},
		EmbedBatching: &BatcherConfig{MaxBatchSize: 3, Window: time.Hour},
	})
	fx.registerWorker(t, "worker-1", nil)

	var wg sync.WaitGroup
	errsSlot := make([]error, 3)
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, errsSlot[i] = fx.router.Execute(context.Background(), RouteRequest{
				ModelID: "demo-model", Task: TaskEmbeddings, Inputs: []string{fmt.Sprint("in", i)},
			})
		}(i)
	}
	wg.Wait()
	for i, err := range errsSlot {
		if err != nil {
			t.Fatalf("req %d: %v", i, err)
		}
	}
	batches := worker.batches()
	if len(batches) != 1 || len(batches[0]) != 3 {
		t.Fatalf("worker embed batches=%v want satu batch 3 input", batches)
	}
}

func TestRouterConfigValidation(t *testing.T) {
	if _, err := NewRouter(RouterConfig{Policy: "ngasal"}); err == nil {
		t.Fatal("policy tak dikenal harus ditolak")
	}
	if _, err := NewRouter(RouterConfig{Policy: PolicyWorkersOnly}); err == nil {
		t.Fatal("workers_only tanpa direktori harus ditolak")
	}
	if _, err := NewRouter(RouterConfig{Policy: PolicyLocalOnly, Local: map[string]LocalBackend{"bad id": {Chat: &fakeChat{}}}}); err == nil {
		t.Fatal("local id invalid harus ditolak")
	}
	route := chatReq("x")
	route.QueueKey = "k"
	if _, err := newRouterFixture(t, RouterConfig{}).router.Execute(context.Background(), RouteRequest{ModelID: "demo-model", Task: TaskChat}); err == nil {
		t.Fatal("chat tanpa prompt/max_tokens harus ditolak")
	}
}
