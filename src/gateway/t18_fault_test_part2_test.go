package gateway

import (
	"context"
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
