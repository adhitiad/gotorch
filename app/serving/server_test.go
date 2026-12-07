package serving

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type fakeInfer struct{}

func (fakeInfer) Infer(_ context.Context, input any) (any, error) {
	return map[string]any{"echo": input}, nil
}

func TestServerBasic(t *testing.T) {
	srv, err := New(Config{MaxBodyBytes: 1024}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("health err=%v status=%v", err, resp.StatusCode)
	}
	resp.Body.Close()

	r, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"hi"}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	if r.StatusCode != 200 {
		t.Fatalf("status=%d", r.StatusCode)
	}
	r.Body.Close()
}

func TestServerAuthAndSizeLimit(t *testing.T) {
	srv, err := New(Config{MaxBodyBytes: 20, Auth: func(r *http.Request) error {
		if r.Header.Get("Authorization") == "" {
			return context.Canceled // sentinel non-nil
		}
		return nil
	}}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, _ := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"hi"}`))
	if r.StatusCode != 401 {
		t.Fatalf("expected 401 got %d", r.StatusCode)
	}
	r.Body.Close()
}

func TestServerModelReportsBackendDiagnostics(t *testing.T) {
	backend := &BackendInfo{Name: "gpu-reference", Kind: 4, Class: "gpu_reference"}
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true, Backend: backend}, fakeInfer{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/model")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	var got ModelInfo
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Backend == nil || got.Backend.Class != "gpu_reference" {
		t.Fatalf("backend = %+v", got.Backend)
	}
	if got.Backend.HardwareAccelerated {
		t.Fatal("gpu-reference must not be reported as hardware accelerated")
	}
}
