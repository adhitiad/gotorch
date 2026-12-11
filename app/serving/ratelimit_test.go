package serving

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestRateLimiterTokenBucket(t *testing.T) {
	now := time.Unix(0, 0)
	limiter, err := newRateLimiter(1, 2, func() time.Time { return now })
	if err != nil {
		t.Fatal(err)
	}
	if !limiter.Allow() {
		t.Fatal("first burst token must be available")
	}
	if !limiter.Allow() {
		t.Fatal("second burst token must be available")
	}
	if limiter.Allow() {
		t.Fatal("empty bucket must reject")
	}
	now = now.Add(500 * time.Millisecond)
	if limiter.Allow() {
		t.Fatal("half a token must not be enough")
	}
	now = now.Add(500 * time.Millisecond)
	if !limiter.Allow() {
		t.Fatal("one refilled token must be available")
	}
}

func TestRateLimiterValidation(t *testing.T) {
	if _, err := NewRateLimiter(0, 1); err == nil {
		t.Fatal("zero rate must be rejected")
	}
	if _, err := NewRateLimiter(1, 0); err == nil {
		t.Fatal("zero burst must be rejected")
	}
	var nilLimiter *RateLimiter
	if !nilLimiter.Allow() {
		t.Fatal("nil limiter must allow")
	}
	if err := nilLimiter.Hook(nil); err != nil {
		t.Fatalf("nil limiter hook: %v", err)
	}
}

func TestServerRateLimit(t *testing.T) {
	limiter, err := NewRateLimiter(1, 1)
	if err != nil {
		t.Fatal(err)
	}
	srv, err := New(Config{RateLimit: limiter.Hook}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// Health dan readiness tidak memakai kuota API.
	for _, path := range []string{"/healthz", "/readyz"} {
		resp, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s status = %d", path, resp.StatusCode)
		}
	}
	post := func() int {
		resp, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"hi"}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if got := post(); got != http.StatusOK {
		t.Fatalf("first request status = %d", got)
	}
	if got := post(); got != http.StatusTooManyRequests {
		t.Fatalf("second request status = %d, want 429", got)
	}
}
