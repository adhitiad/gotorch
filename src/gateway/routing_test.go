package gateway

import (
	"context"
	"errors"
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
