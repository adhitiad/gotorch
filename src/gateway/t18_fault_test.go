package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// t18FaultChat adalah backend chat yang dapat disuntik kegagalannya untuk
// pengujian keandalan gateway T18.3 (lokal/loopback, bukan multi-host).
type t18FaultChat struct {
	generate func(ctx context.Context, prompt string, maxTokens int) (string, Usage, error)
	stream   func(ctx context.Context, prompt string, maxTokens int, emit func(string) error) (Usage, error)
}

func (m *t18FaultChat) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	if m.generate != nil {
		return m.generate(ctx, prompt, maxTokens)
	}
	return "ok", Usage{PromptTokens: 1, CompletionTokens: 1}, nil
}

func (m *t18FaultChat) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(string) error) (Usage, error) {
	if m.stream != nil {
		return m.stream(ctx, prompt, maxTokens, emit)
	}
	if err := emit("ok"); err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: 1, CompletionTokens: 1}, nil
}

func newT18FaultServer(t *testing.T, cfg Config, chat ChatBackend) *httptest.Server {
	t.Helper()
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, cfg)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	return httptest.NewServer(srv.Handler())
}

func postT18Chat(t *testing.T, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	return res
}

func decodeT18GatewayError(t *testing.T, res *http.Response) map[string]any {
	t.Helper()
	defer res.Body.Close()
	var payload map[string]any
	if err := json.NewDecoder(res.Body).Decode(&payload); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	return payload
}

// TestT18GatewayWorkerLoss mensimulasikan kehilangan worker (executor
// mengembalikan error) dan memastikan gateway memetakan kegagalan secara
// terstruktur tanpa panic (T18.3, lokal).
func TestT18GatewayWorkerLoss(t *testing.T) {
	chat := &t18FaultChat{
		generate: func(context.Context, string, int) (string, Usage, error) {
			return "", Usage{}, errors.New("worker unavailable")
		},
	}
	ts := newT18FaultServer(t, Config{}, chat)
	defer ts.Close()

	res := postT18Chat(t, ts.URL, `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`)
	if res.StatusCode != http.StatusInternalServerError {
		body, _ := io.ReadAll(res.Body)
		res.Body.Close()
		t.Fatalf("status = %d, want 500; body=%s", res.StatusCode, body)
	}
	payload := decodeT18GatewayError(t, res)
	errObj, _ := payload["error"].(map[string]any)
	if errObj["type"] != "internal_error" {
		t.Fatalf("error.type = %v, want internal_error", errObj["type"])
	}
	// Pesan internal worker tidak boleh bocor ke klien.
	if msg, _ := errObj["message"].(string); strings.Contains(msg, "worker unavailable") {
		t.Fatalf("internal worker error leaked to client: %q", msg)
	}
}

// TestT18GatewayNetworkPartition mensimulasikan partisi jaringan/timeout
// worker sebagai error konteks dari executor (T18.3, lokal/simulasi).
func TestT18GatewayNetworkPartition(t *testing.T) {
	chat := &t18FaultChat{
		generate: func(ctx context.Context, _ string, _ int) (string, Usage, error) {
			select {
			case <-ctx.Done():
				return "", Usage{}, ctx.Err()
			case <-time.After(200 * time.Millisecond):
				return "", Usage{}, context.DeadlineExceeded
			}
		},
	}
	ts := newT18FaultServer(t, Config{MaxRequestDuration: 30 * time.Millisecond}, chat)
	defer ts.Close()

	res := postT18Chat(t, ts.URL, `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`)
	// Timeout/partisi dapat dipetakan sebagai 408/499/504 tergantung jalur
	// pembatalan; yang penting bounded dan terstruktur (tanpa hang).
	switch res.StatusCode {
	case http.StatusGatewayTimeout, http.StatusRequestTimeout, 499:
		// ok
	default:
		body, _ := io.ReadAll(res.Body)
		res.Body.Close()
		t.Fatalf("status = %d, want timeout/cancel status; body=%s", res.StatusCode, body)
	}
	io.Copy(io.Discard, res.Body)
	res.Body.Close()
}

// TestT18GatewaySlowStream mensimulasikan stream lambat yang dibatalkan oleh
// konteks klien/server (T18.3, lokal).
func TestT18GatewaySlowStream(t *testing.T) {
	block := make(chan struct{})
	chat := &t18FaultChat{
		stream: func(ctx context.Context, _ string, _ int, emit func(string) error) (Usage, error) {
			if err := emit("delta-1"); err != nil {
				return Usage{}, err
			}
			select {
			case <-ctx.Done():
				return Usage{}, ctx.Err()
			case <-block:
				return Usage{PromptTokens: 1, CompletionTokens: 1}, nil
			}
		},
	}
	ts := newT18FaultServer(t, Config{MaxRequestDuration: 50 * time.Millisecond}, chat)
	defer ts.Close()
	t.Cleanup(func() { close(block) })

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"t18-chat","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer res.Body.Close()
	// Server harus mengakhiri respons (SSE error/end) tanpa menggantung.
	_, _ = io.ReadAll(res.Body)
	if res.StatusCode != http.StatusOK {
		t.Fatalf("stream status = %d, want 200 (SSE channel)", res.StatusCode)
	}
}

// TestT18GatewayCorruptedMetadata memastikan metadata/body rusak ditolak
// dengan error terstruktur yang bounded (T18.3, lokal).
func TestT18GatewayCorruptedMetadata(t *testing.T) {
	chat := &t18FaultChat{}
	ts := newT18FaultServer(t, Config{MaxBodyBytes: 128}, chat)
	defer ts.Close()

	cases := []struct {
		name string
		body string
		want int
	}{
		{name: "malformed_json", body: `{"model":`, want: http.StatusBadRequest},
		{name: "unknown_field", body: `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}],"bogus":1}`, want: http.StatusBadRequest},
		{name: "unknown_model", body: `{"model":"nope","messages":[{"role":"user","content":"hi"}]}`, want: http.StatusNotFound},
		{name: "oversized_body", body: `{"model":"t18-chat","messages":[{"role":"user","content":"` + strings.Repeat("x", 256) + `"}]}`, want: http.StatusRequestEntityTooLarge},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := postT18Chat(t, ts.URL, tc.body)
			if res.StatusCode != tc.want {
				body, _ := io.ReadAll(res.Body)
				res.Body.Close()
				t.Fatalf("status = %d, want %d; body=%s", res.StatusCode, tc.want, body)
			}
			io.Copy(io.Discard, res.Body)
			res.Body.Close()
		})
	}
}

// TestT18GatewayQueueSaturation memastikan batas konkurensi tenant menolak
// kelebihan beban dengan 429 terstruktur (T18.3, lokal).
func TestT18GatewayQueueSaturation(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseNow := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseNow)

	chat := &t18FaultChat{
		generate: func(ctx context.Context, _ string, _ int) (string, Usage, error) {
			select {
			case <-started:
			default:
				close(started)
			}
			select {
			case <-ctx.Done():
				return "", Usage{}, ctx.Err()
			case <-release:
				return "ok", Usage{PromptTokens: 1, CompletionTokens: 1}, nil
			}
		},
	}
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, Config{
		AuthToken: "secret-token",
		DefaultTenantQuota: TenantQuota{
			MaxConcurrent: 1,
			RatePerSecond: 100,
			Burst:         100,
		},
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`
	// Permintaan pertama menahan slot konkurensi.
	firstDone := make(chan *http.Response, 1)
	go func() {
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer secret-token")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			firstDone <- nil
			return
		}
		firstDone <- res
	}()

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not reach backend")
	}

	// Permintaan kedua harus ditolak karena slot penuh.
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer secret-token")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("second Do: %v", err)
	}
	if res.StatusCode != http.StatusTooManyRequests {
		b, _ := io.ReadAll(res.Body)
		res.Body.Close()
		t.Fatalf("saturation status = %d, want 429; body=%s", res.StatusCode, b)
	}
	payload := decodeT18GatewayError(t, res)
	errObj, _ := payload["error"].(map[string]any)
	if errObj["code"] != "rate_limited" {
		t.Fatalf("error.code = %v, want rate_limited", errObj["code"])
	}

	// Lepaskan permintaan pertama dan pastikan selesai bersih.
	releaseNow()
	select {
	case firstRes := <-firstDone:
		if firstRes == nil {
			t.Fatal("first request failed")
		}
		io.Copy(io.Discard, firstRes.Body)
		firstRes.Body.Close()
		if firstRes.StatusCode != http.StatusOK {
			t.Fatalf("first status = %d, want 200", firstRes.StatusCode)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not complete after release")
	}
}

// TestT18GatewayBoundedGoroutineLeak memastikan tidak ada kebocoran goroutine
// yang jelas setelah burst request selesai (T18.4, bounded/local; bukan soak
// durasi panjang).
func TestT18GatewayBoundedGoroutineLeak(t *testing.T) {
	chat := &t18FaultChat{}
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, Config{})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())

	// Warm up.
	for i := 0; i < 10; i++ {
		res := postT18Chat(t, ts.URL, `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`)
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
	}

	runtime.GC()
	time.Sleep(50 * time.Millisecond)
	before := runtime.NumGoroutine()

	for i := 0; i < 50; i++ {
		res := postT18Chat(t, ts.URL, `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`)
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
	}

	ts.Close()
	runtime.GC()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
		after := runtime.NumGoroutine()
		// Toleransi kecil untuk goroutine runtime/test background.
		if after <= before+5 {
			return
		}
	}
	after := runtime.NumGoroutine()
	t.Fatalf("possible goroutine leak: before=%d after=%d", before, after)
}

// BenchmarkT18GatewayChatThroughput mengukur throughput gateway lokal (chat)
// sebagai metrik dasar P22-006. Ini micro-benchmark lokal/in-process; bukan
// klaim throughput produksi.
func BenchmarkT18GatewayChatThroughput(b *testing.B) {
	chat := &t18FaultChat{}
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, Config{})
	if err != nil {
		b.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
		if err != nil {
			b.Fatalf("NewRequest: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			b.Fatalf("Do: %v", err)
		}
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		if res.StatusCode != http.StatusOK {
			b.Fatalf("status=%d", res.StatusCode)
		}
	}
}

// TestT18GatewaySoakOptIn menjalankan burst request gateway lebih lama untuk
// observasi kebocoran goroutine/request (P22-006/P22-007).
// Opt-in: set GOTORCH_SOAK_DURATION (mis. 30s, 2m). Tanpa env var, tes di-skip.
func TestT18GatewaySoakOptIn(t *testing.T) {
	durStr := os.Getenv("GOTORCH_SOAK_DURATION")
	if durStr == "" {
		t.Skip("opt-in: set GOTORCH_SOAK_DURATION (e.g. 30s, 2m)")
	}
	dur, err := time.ParseDuration(durStr)
	if err != nil || dur <= 0 {
		t.Fatalf("invalid GOTORCH_SOAK_DURATION %q: %v", durStr, err)
	}

	chat := &t18FaultChat{}
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, Config{})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`
	runtime.GC()
	time.Sleep(50 * time.Millisecond)
	before := runtime.NumGoroutine()
	deadline := time.Now().Add(dur)
	iters := 0
	for time.Now().Before(deadline) {
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("Do: %v", err)
		}
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Fatalf("status=%d", res.StatusCode)
		}
		iters++
		if iters%200 == 0 {
			runtime.GC()
			after := runtime.NumGoroutine()
			if after > before+30 {
				t.Fatalf("possible goroutine leak after %d iters: before=%d after=%d", iters, before, after)
			}
		}
	}
	runtime.GC()
	time.Sleep(100 * time.Millisecond)
	after := runtime.NumGoroutine()
	t.Logf("soak ok: duration=%s iters=%d goroutines_before=%d goroutines_after=%d", dur, iters, before, after)
	if after > before+30 {
		t.Fatalf("possible goroutine leak: before=%d after=%d iters=%d", before, after, iters)
	}
}

// TestT18GatewayOverloadMetrics mencatat metrik dasar throughput/overload/utilization
// gateway lokal (P22-006): started/completed/failed/active, 429 saat saturasi,
// dan pemulihan setelah beban turun. Queue-wait eksplisit tidak ada karena
// desain gateway ini menolak saat batas konkurensi penuh (429 immediate reject),
// bukan antrean tunggu berbasis waktu.
func TestT18GatewayOverloadMetrics(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseNow := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseNow)

	chat := &t18FaultChat{
		generate: func(ctx context.Context, _ string, _ int) (string, Usage, error) {
			select {
			case <-started:
			default:
				close(started)
			}
			select {
			case <-ctx.Done():
				return "", Usage{}, ctx.Err()
			case <-release:
				return "ok", Usage{PromptTokens: 1, CompletionTokens: 1}, nil
			}
		},
	}
	srv, err := NewServer([]Model{{ID: "t18-chat", Chat: chat, ContextLimit: 2048}}, Config{
		AuthToken: "secret-token",
		DefaultTenantQuota: TenantQuota{
			MaxConcurrent: 1,
			RatePerSecond: 1000,
			Burst:         1000,
		},
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{"model":"t18-chat","messages":[{"role":"user","content":"hi"}]}`
	firstDone := make(chan int, 1)
	go func() {
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer secret-token")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			firstDone <- 0
			return
		}
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		firstDone <- res.StatusCode
	}()

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not start")
	}

	// Saat slot penuh, request baru ditolak (overload/queue-full by rejection).
	var rejected int
	for i := 0; i < 5; i++ {
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer secret-token")
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("reject request %d: %v", i, err)
		}
		io.Copy(io.Discard, res.Body)
		res.Body.Close()
		if res.StatusCode == http.StatusTooManyRequests {
			rejected++
		}
	}
	if rejected == 0 {
		t.Fatal("expected at least one 429 during saturation")
	}

	st := srv.Stats()
	if st.Active != 1 {
		t.Fatalf("active during saturation = %d, want 1", st.Active)
	}
	if st.Started < 1 {
		t.Fatalf("started = %d, want >=1", st.Started)
	}

	// Recovery: lepaskan beban, request berikutnya harus sukses.
	releaseNow()
	select {
	case code := <-firstDone:
		if code != http.StatusOK {
			t.Fatalf("first status=%d, want 200", code)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not finish")
	}

	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer secret-token")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("recovery request: %v", err)
	}
	io.Copy(io.Discard, res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("recovery status=%d, want 200", res.StatusCode)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		st = srv.Stats()
		if st.Active == 0 && st.Completed >= 2 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	st = srv.Stats()
	if st.Active != 0 {
		t.Fatalf("active after recovery = %d, want 0", st.Active)
	}
	if st.Completed < 2 {
		t.Fatalf("completed=%d, want >=2", st.Completed)
	}
	if st.Failed != 0 {
		t.Fatalf("failed=%d, want 0 (rejections are 429 responses, not backend failures)", st.Failed)
	}
	// started includes accepted requests; rejected 429s may be counted as started/denied by implementation.
	if st.Started < st.Completed {
		t.Fatalf("started=%d < completed=%d", st.Started, st.Completed)
	}
	t.Logf("stats: started=%d completed=%d failed=%d active=%d rejected_429=%d", st.Started, st.Completed, st.Failed, st.Active, rejected)
}
