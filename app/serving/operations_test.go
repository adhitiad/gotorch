package serving

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// Tes di berkas ini mem-pin kelas hasil operasional (status code) yang
// menjadi dasar indikator gaya SLO di SERVING_API.md §SLO-like operational
// metrics: 503 not ready, 502 gagal inferensi, 504 timeout.

type failingInfer struct{ err error }

func (f failingInfer) Infer(_ context.Context, _ any) (any, error) { return nil, f.err }

type blockingInfer struct{}

func (blockingInfer) Infer(ctx context.Context, _ any) (any, error) {
	<-ctx.Done()
	return nil, ctx.Err()
}

func TestServerNotReadyReturns503(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: false}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for _, path := range []string{"/v1/infer", "/v1/chat/completions"} {
		resp, err := http.Post(ts.URL+path, "application/json", strings.NewReader(`{"input":"hi","messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("%s: status=%d want 503 saat model tidak ready", path, resp.StatusCode)
		}
	}
}

func TestServerInferenceFailureReturns502(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, failingInfer{err: errors.New("backend mati")})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status=%d want 502 untuk kegagalan inferensi", resp.StatusCode)
	}
}

func TestServerInferenceTimeoutReturns504(t *testing.T) {
	srv, err := New(Config{RequestTimeout: 20 * time.Millisecond}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, blockingInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusRequestTimeout {
		t.Fatalf("status=%d want 504 saat RequestTimeout habis", resp.StatusCode)
	}
}
