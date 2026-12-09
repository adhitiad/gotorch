package gateway

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// countingStreamExec memancarkan daftar delta tetap dan menghitung emit
// yang berhasil masuk pipe.
type countingStreamExec struct {
	deltas  []string
	emitted atomic.Int32
	started chan struct{}
}

func (c *countingStreamExec) Chat(context.Context, CapabilityDescriptor, string, int, string) (string, Usage, error) {
	return "plain", Usage{}, nil
}

func (c *countingStreamExec) ChatStream(_ context.Context, _ CapabilityDescriptor, _ string, _ int, _ string, emit func(string) error) (Usage, error) {
	select {
	case c.started <- struct{}{}:
	default:
	}
	for _, d := range c.deltas {
		if err := emit(d); err != nil {
			return Usage{}, err
		}
		c.emitted.Add(1)
	}
	return Usage{PromptTokens: 1, CompletionTokens: len(c.deltas)}, nil
}

func (c *countingStreamExec) Embed(_ context.Context, _ CapabilityDescriptor, inputs []string) ([][]float64, error) {
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{1}
	}
	return out, nil
}

func TestStreamPipeBackpressureSlowConsumer(t *testing.T) {
	exec := &countingStreamExec{deltas: []string{"d1", "d2", "d3", "d4", "d5", "d6"}, started: make(chan struct{}, 1)}
	fx := newRouterFixture(t, RouterConfig{
		Policy:            PolicyWorkersOnly,
		Executors:         map[string]WorkerExecutor{"worker-1": exec},
		StreamBufferItems: 2,
	})
	fx.registerWorker(t, "worker-1", nil)

	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	var mu sync.Mutex
	var consumed []string
	emit := func(delta string) error {
		select {
		case entered <- struct{}{}:
		default:
		}
		<-release
		mu.Lock()
		consumed = append(consumed, delta)
		mu.Unlock()
		return nil
	}
	req := chatReq("stream")
	req.Emit = emit
	done := make(chan error, 1)
	go func() { _, err := fx.router.Execute(context.Background(), req); done <- err }()

	<-entered
	// Produser terblokir di buffer penuh: 1 di tangan relay (macet di Emit)
	// + 2 di pipe = 3 emit sukses, eksekusi belum selesai.
	waitFor(t, "produser terblokir di buffer penuh", func() bool { return exec.emitted.Load() == 3 })
	select {
	case err := <-done:
		t.Fatalf("execute selesai padahal konsumen lambat: %v", err)
	default:
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if strings.Join(consumed, ",") != "d1,d2,d3,d4,d5,d6" {
		t.Fatalf("consumed=%v", consumed)
	}
}

func TestStreamCancellationAndDeadlineReleaseWorker(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", func(d *CapabilityDescriptor) { d.MaxConcurrent = 1 })

	ctx, cancel := context.WithCancel(context.Background())
	req := chatReq("stream-cancel")
	req.Emit = func(string) error { return nil }
	done := make(chan error, 1)
	go func() { _, err := fx.router.Execute(ctx, req); done <- err }()
	waitStarted(t, worker.started)
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v want canceled", err)
	}
	if !worker.sawCtxErr.Load() {
		t.Fatal("executor tidak melihat cancellation context")
	}
	// Slot worker lepas: job berikut pada worker yang sama jalan.
	close(worker.gate)
	if _, err := fx.router.Execute(context.Background(), chatReq("after")); err != nil {
		t.Fatalf("job sesudah cancel: %v", err)
	}
	if stats := fx.router.Stats(); stats.Pending != 0 {
		t.Fatalf("stats=%+v", stats)
	}

	// Deadline di tengah stream juga melepaskan worker.
	worker.gate = make(chan struct{})
	worker.sawCtxErr.Store(false)
	dctx, dcancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer dcancel()
	req2 := chatReq("stream-deadline")
	req2.Emit = func(string) error { return nil }
	if _, err := fx.router.Execute(dctx, req2); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err=%v want deadline", err)
	}
	if !worker.sawCtxErr.Load() {
		t.Fatal("executor tidak melihat deadline")
	}
	close(worker.gate)
}

func TestStreamEmitErrorStopsProducer(t *testing.T) {
	exec := &countingStreamExec{deltas: []string{"d1", "d2", "d3", "d4", "d5"}, started: make(chan struct{}, 1)}
	fx := newRouterFixture(t, RouterConfig{
		Policy:            PolicyWorkersOnly,
		Executors:         map[string]WorkerExecutor{"worker-1": exec},
		StreamBufferItems: 1,
	})
	fx.registerWorker(t, "worker-1", nil)

	errClientGone := errors.New("client pergi")
	var mu sync.Mutex
	var consumed []string
	req := chatReq("stream")
	req.Emit = func(delta string) error {
		mu.Lock()
		consumed = append(consumed, delta)
		mu.Unlock()
		if delta == "d2" {
			return errClientGone
		}
		return nil
	}
	if _, err := fx.router.Execute(context.Background(), req); !errors.Is(err, errClientGone) {
		t.Fatalf("err=%v want client gone", err)
	}
	if exec.emitted.Load() > 3 {
		t.Fatalf("produser emitted=%d want <=3 (berhenti oleh backpressure-cancel)", exec.emitted.Load())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(consumed) != 2 {
		t.Fatalf("consumed=%v want berhenti di d2", consumed)
	}
	// Worker bisa dipakai lagi.
	if _, err := fx.router.Execute(context.Background(), chatReq("again")); err != nil {
		t.Fatal(err)
	}
}

func TestSessionAffinityStickyDrainFailoverAndTTL(t *testing.T) {
	w1 := newFakeWorkerExec()
	w2 := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": w1, "worker-2": w2},
	})
	fx.registerWorker(t, "worker-1", nil)
	fx.registerWorker(t, "worker-2", nil)
	ctx := context.Background()

	sessionReq := func(prompt string) RouteRequest {
		req := chatReq(prompt)
		req.SessionID = "sess-1"
		return req
	}
	res, err := fx.router.Execute(ctx, sessionReq("one"))
	if err != nil {
		t.Fatal(err)
	}
	if res.WorkerID != "worker-1" {
		t.Fatalf("job1 worker=%s", res.WorkerID)
	}
	w1.mu.Lock()
	sessions := append([]string(nil), w1.sessions...)
	w1.mu.Unlock()
	if len(sessions) == 0 || sessions[0] != "sess-1" {
		t.Fatalf("session diteruskan ke executor=%v", sessions)
	}
	// Kuras sinyal started job pertama agar sinkronisasi berikutnya tepat.
	if got := waitStarted(t, w1.started); got != "one" {
		t.Fatalf("started=%q want one", got)
	}

	// Blokir worker-1 dengan job tanpa sesi; job sesi berikutnya tetap
	// memilih worker-1 (afinita) walau worker-2 idle.
	w1.gate = make(chan struct{})
	blockerDone := make(chan error, 1)
	go func() { _, err := fx.router.Execute(ctx, chatReq("blocker")); blockerDone <- err }()
	if got := waitStarted(t, w1.started); got != "blocker" {
		t.Fatalf("started=%q want blocker mulai di worker-1", got)
	}
	sessionDone := make(chan RouteResult, 1)
	sessionErr := make(chan error, 1)
	go func() {
		res, err := fx.router.Execute(ctx, sessionReq("two"))
		sessionDone <- res
		sessionErr <- err
	}()
	if got := waitStarted(t, w1.started); got != "two" {
		t.Fatalf("job sesi mulai di %q want worker-1 (label two)", got)
	}
	if chat, _, _ := w2.counts(); chat != 0 {
		t.Fatalf("worker-2 dipakai padahal afinita ke worker-1: %d", chat)
	}
	close(w1.gate)
	if err := <-blockerDone; err != nil {
		t.Fatal(err)
	}
	if err := <-sessionErr; err != nil {
		t.Fatal(err)
	}
	res = <-sessionDone
	if res.WorkerID != "worker-1" {
		t.Fatalf("job2 worker=%s want worker-1", res.WorkerID)
	}

	// Worker afinita draining: sesi failover ke worker-2 dan afinita mengikuti.
	if err := fx.dir.BeginDrain(ctx, "", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	res, err = fx.router.Execute(ctx, sessionReq("three"))
	if err != nil {
		t.Fatal(err)
	}
	if res.WorkerID != "worker-2" {
		t.Fatalf("job3 worker=%s want failover worker-2", res.WorkerID)
	}
	fx.router.mu.Lock()
	rec := fx.router.affinity[affinityKey("", "sess-1", "demo-model")]
	fx.router.mu.Unlock()
	if rec.workerID != "worker-2" {
		t.Fatalf("afinita=%+v want worker-2", rec)
	}

	// TTL afinita: sesudah kedaluwarsa entri dibuang malas dan diperbarui
	// oleh eksekusi sukses berikutnya.
	expiresBefore := rec.expires
	fx.clock.Advance(6 * time.Minute)
	// Lease direktori worker-2 juga kedaluwarsa pada jam yang sama:
	// registrasi ulang adalah jalan hidupkan kembali.
	fx.registerWorker(t, "worker-2", nil)
	res, err = fx.router.Execute(ctx, sessionReq("four"))
	if err != nil {
		t.Fatal(err)
	}
	if res.WorkerID != "worker-2" {
		t.Fatalf("job4 worker=%s", res.WorkerID)
	}
	fx.router.mu.Lock()
	recAfter := fx.router.affinity[affinityKey("", "sess-1", "demo-model")]
	fx.router.mu.Unlock()
	if !recAfter.expires.After(expiresBefore) {
		t.Fatalf("afinita tidak diperbarui: sebelum %v sesudah %v", expiresBefore, recAfter.expires)
	}
}

func TestStreamRestartExplicitPermissionOnly(t *testing.T) {
	w1 := newFakeWorkerExec()
	w2 := newFakeWorkerExec()
	w1.streamFailAfterDelta.Store(true)
	fx := newRouterFixture(t, RouterConfig{
		Policy:      PolicyWorkersOnly,
		Executors:   map[string]WorkerExecutor{"worker-1": w1, "worker-2": w2},
		MaxAttempts: 3,
	})
	fx.registerWorker(t, "worker-1", nil)
	fx.registerWorker(t, "worker-2", nil)

	var deltas []string
	req := chatReq("x")
	req.AllowStreamRestart = true
	req.Emit = func(d string) error { deltas = append(deltas, d); return nil }
	res, err := fx.router.Execute(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if res.WorkerID != "worker-2" || res.Attempts != 2 {
		t.Fatalf("res=%+v want restart sukses di worker-2 attempts=2", res)
	}
	if len(deltas) != 2 || deltas[0] != "partial" || deltas[1] != "ok" {
		t.Fatalf("deltas=%v want [partial ok] (restart dari awal secara eksplisit)", deltas)
	}
}

func TestWorkerLossMidStreamRunningJobCompletes(t *testing.T) {
	worker := newFakeWorkerExec()
	worker.gate = make(chan struct{})
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)
	ctx := context.Background()

	done := make(chan error, 1)
	var deltas []string
	go func() {
		req := chatReq("stream")
		req.Emit = func(d string) error { deltas = append(deltas, d); return nil }
		_, err := fx.router.Execute(ctx, req)
		done <- err
	}()
	waitStarted(t, worker.started)
	// Worker hilang di tengah jalan: drain + lease kedaluwarsa tidak
	// membatalkan job yang sudah ter-dispatch.
	if err := fx.dir.BeginDrain(ctx, "", "worker-1", "demo-model"); err != nil {
		t.Fatal(err)
	}
	fx.clock.Advance(time.Minute)
	close(worker.gate)
	if err := <-done; err != nil {
		t.Fatalf("job berjalan harus selesai walau worker hilang: %v", err)
	}
	if len(deltas) == 0 {
		t.Fatal("tidak ada delta terkirim")
	}
	// Job baru: tidak ada kandidat.
	if _, err := fx.router.Execute(ctx, chatReq("baru")); !errors.Is(err, ErrNoEligibleWorker) {
		t.Fatalf("err=%v want no eligible", err)
	}
}

func TestHTTPRouterSessionHeaders(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	local := &fakeChat{text: "local", usage: Usage{PromptTokens: 1, CompletionTokens: 1}}
	srv, err := NewServer([]Model{{ID: "demo-model", Chat: local}}, Config{Router: fx.router})
	if err != nil {
		t.Fatal(err)
	}
	fx.registerWorker(t, "worker-1", nil)
	h := srv.Handler()
	payload := `{"model":"demo-model","messages":[{"role":"user","content":"hi"}],"stream":true}`

	rec := doRequest(t, h, "POST", "/v1/chat/completions", payload, map[string]string{"X-Session-Id": "bad session"})
	if rec.Code != 400 || errorCode(t, rec) != "invalid_session" {
		t.Fatalf("session buruk=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "POST", "/v1/chat/completions", payload, map[string]string{"X-Gateway-Allow-Restart": "yes"})
	if rec.Code != 400 {
		t.Fatalf("restart header=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "POST", "/v1/chat/completions", payload, map[string]string{"X-Session-Id": "sess-http"})
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "[DONE]") {
		t.Fatalf("stream=%d %s", rec.Code, rec.Body.String())
	}
	worker.mu.Lock()
	sessions := append([]string(nil), worker.sessions...)
	worker.mu.Unlock()
	found := false
	for _, s := range sessions {
		if s == "sess-http" {
			found = true
		}
	}
	if !found {
		t.Fatalf("session tidak diteruskan ke worker: %v", sessions)
	}
}
