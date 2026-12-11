package gateway

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"
)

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
