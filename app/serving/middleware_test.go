package serving

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestServerStructuredLogging(t *testing.T) {
	var buf bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&buf, nil))
	srv, err := New(Config{Logger: logger}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	var entry map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &entry); err != nil {
		t.Fatalf("log line: %v (%q)", err, buf.String())
	}
	if entry["msg"] != "http_request" || entry["path"] != "/healthz" || entry["method"] != "GET" {
		t.Fatalf("log entry = %+v", entry)
	}
	if entry["status"] != float64(http.StatusOK) {
		t.Fatalf("status field = %v", entry["status"])
	}
	if id, _ := entry["request_id"].(string); id == "" {
		t.Fatalf("request_id missing: %+v", entry)
	}
}

func TestRequestIDSanitization(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"client-abc", "client-abc"},
		{"  client-abc  ", "client-abc"},
		{"", ""},
		{"bad\tid", ""},
		{"bad\nid", ""},
		{strings.Repeat("a", 129), ""},
	}
	for _, tc := range cases {
		if got := sanitizeRequestID(tc.in); got != tc.want {
			t.Fatalf("sanitizeRequestID(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestServerRequestIDRoundTrip(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	req, err := http.NewRequest(http.MethodGet, ts.URL+"/healthz", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("X-Request-ID", "client-abc")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if got := resp.Header.Get("X-Request-ID"); got != "client-abc" {
		t.Fatalf("request id = %q", got)
	}
}

type bigInfer struct{}

func (bigInfer) Infer(context.Context, any) (any, error) {
	return strings.Repeat("x", 512), nil
}

func TestServerResponseSizeLimit(t *testing.T) {
	srv, err := New(Config{MaxResponseBytes: 64}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, bigInfer{})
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
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatal(err)
	}
	if body["error"] != "response too large" {
		t.Fatalf("body = %+v", body)
	}
}

func TestServerRejectsOversizedAndTrailingJSON(t *testing.T) {
	srv, err := New(Config{MaxBodyBytes: 8}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"0123456789"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status = %d", resp.StatusCode)
	}

	srv2, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts2 := httptest.NewServer(srv2.Handler())
	defer ts2.Close()
	resp, err = http.Post(ts2.URL+"/v1/infer", "application/json", strings.NewReader(`{"input":"a"}{"input":"b"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("trailing JSON status = %d", resp.StatusCode)
	}
}

func TestServerAuthDoesNotBlockHealth(t *testing.T) {
	srv, err := New(Config{Auth: func(*http.Request) error { return context.Canceled }},
		ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health status = %d", resp.StatusCode)
	}
	resp, err = http.Get(ts.URL + "/v1/model")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("model status = %d, want 401", resp.StatusCode)
	}
}
