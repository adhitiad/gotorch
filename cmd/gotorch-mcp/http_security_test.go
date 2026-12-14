package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

func TestHTTPOriginValidation(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{AllowedOrigins: []string{"https://app.example.com"}})
	url := base + "/mcp"
	body := modernRequest(`"31"`, "server/discover", modernProtocol, "{}")

	cases := []struct {
		origin string
		status int
		code   int
	}{
		{"", http.StatusOK, 0},
		{"http://127.0.0.1:3000", http.StatusOK, 0},
		{"http://localhost:3000", http.StatusOK, 0},
		{"https://[::1]:8443", http.StatusOK, 0},
		{"https://app.example.com", http.StatusOK, 0},
		{"https://app.example.com:443", http.StatusOK, 0},
		{"https://evil.example", http.StatusForbidden, codeInvalidRequest},
		{"null", http.StatusForbidden, codeInvalidRequest},
		{"https://app.example.com/path", http.StatusForbidden, codeInvalidRequest},
		{"ftp://app.example.com", http.StatusForbidden, codeInvalidRequest},
	}
	for _, tc := range cases {
		headers := modernHTTPHeaders("server/discover", "")
		if tc.origin != "" {
			headers["Origin"] = tc.origin
		}
		result := doHTTP(t, client, http.MethodPost, url, body, headers)
		if result.status != tc.status {
			t.Fatalf("origin %q status=%d want %d body=%s", tc.origin, result.status, tc.status, result.body)
		}
		if tc.code != 0 {
			if code := rpcErrorCode(t, result); code != tc.code {
				t.Fatalf("origin %q code=%d want %d", tc.origin, code, tc.code)
			}
		}
	}
}

func TestHTTPRejectsInvalidAllowedOrigin(t *testing.T) {
	for _, origin := range []string{"app.example.com", "https://app.example.com/path", ""} {
		if _, err := NewServer(testCatalog(t)).StreamableHTTPHandler(HTTPOptions{AllowedOrigins: []string{origin}}); err == nil {
			t.Fatalf("allowed origin %q must be rejected", origin)
		}
	}
}

func TestHTTPBearerAuth(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{Token: "secret-token"})
	url := base + "/mcp"
	body := `{"jsonrpc":"2.0","id":1,"method":"ping"}`

	missing := doHTTP(t, client, http.MethodPost, url, body, baseHTTPHeaders())
	if missing.status != http.StatusUnauthorized {
		t.Fatalf("missing token status=%d want 401", missing.status)
	}
	if missing.header.Get("WWW-Authenticate") == "" {
		t.Fatal("401 must include WWW-Authenticate")
	}

	wrongHeaders := baseHTTPHeaders()
	wrongHeaders["Authorization"] = "Bearer wrong"
	if wrong := doHTTP(t, client, http.MethodPost, url, body, wrongHeaders); wrong.status != http.StatusUnauthorized {
		t.Fatalf("wrong token status=%d want 401", wrong.status)
	}

	okHeaders := baseHTTPHeaders()
	okHeaders["Authorization"] = "Bearer secret-token"
	if ok := doHTTP(t, client, http.MethodPost, url, body, okHeaders); ok.status != http.StatusOK {
		t.Fatalf("valid token status=%d body=%s", ok.status, ok.body)
	}

	if health := doHTTP(t, client, http.MethodGet, base+"/healthz", "", nil); health.status != http.StatusOK {
		t.Fatalf("health status=%d want 200", health.status)
	}
}

func TestHTTPBounds(t *testing.T) {
	t.Run("body", func(t *testing.T) {
		base, client := newTestHTTP(t, HTTPOptions{MaxBodyBytes: 16})
		result := doHTTP(t, client, http.MethodPost, base+"/mcp", modernRequest(`"41"`, "server/discover", modernProtocol, "{}"), modernHTTPHeaders("server/discover", ""))
		if result.status != http.StatusRequestEntityTooLarge {
			t.Fatalf("status=%d want 413 body=%s", result.status, result.body)
		}
		if code := rpcErrorCode(t, result); code != codeInvalidRequest {
			t.Fatalf("code=%d want %d", code, codeInvalidRequest)
		}
	})

	t.Run("response", func(t *testing.T) {
		base, client := newTestHTTP(t, HTTPOptions{MaxResponseBytes: 32})
		result := doHTTP(t, client, http.MethodPost, base+"/mcp", modernRequest(`"42"`, "server/discover", modernProtocol, "{}"), modernHTTPHeaders("server/discover", ""))
		if result.status != http.StatusInternalServerError {
			t.Fatalf("status=%d want 500 body=%s", result.status, result.body)
		}
		if code := rpcErrorCode(t, result); code != codeInternalError {
			t.Fatalf("code=%d want %d", code, codeInternalError)
		}
	})
}

// blockingBody menahan request pertama di dalam io.ReadAll sehingga slot
// konkurensi tetap terpakai saat request kedua dikirim.
type blockingBody struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
	sent    bool
	payload []byte
}

func (b *blockingBody) Read(p []byte) (int, error) {
	b.once.Do(func() { close(b.started) })
	<-b.release
	if b.sent {
		return 0, io.EOF
	}
	b.sent = true
	return copy(p, b.payload), nil
}

func TestHTTPConcurrencyLimit(t *testing.T) {
	handler, err := NewServer(testCatalog(t)).StreamableHTTPHandler(HTTPOptions{MaxConcurrent: 1})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(handler)
	defer server.Close()

	body := &blockingBody{
		started: make(chan struct{}),
		release: make(chan struct{}),
		payload: []byte(modernRequest(`"81"`, "server/discover", modernProtocol, "{}")),
	}
	// Lepaskan body yang terblokir pada semua jalur keluar (termasuk Fatalf)
	// agar server.Close() tidak menggantung pada koneksi yang belum selesai.
	releaseOnce := sync.Once{}
	releaseBody := func() { releaseOnce.Do(func() { close(body.release) }) }
	t.Cleanup(releaseBody)
	req, err := http.NewRequest(http.MethodPost, server.URL+"/mcp", body)
	if err != nil {
		t.Fatal(err)
	}
	for key, value := range modernHTTPHeaders("server/discover", "") {
		req.Header.Set(key, value)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		resp, err := server.Client().Do(req)
		if err != nil {
			return
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}()

	<-body.started
	// Sinyal started berarti klien mulai menulis, bukan server sudah
	// memegang slot konkurensi. Poll sampai 503 membuktikan slot memang
	// terpegang tanpa asumsi urutan jadwal (race yang sebelumnya dapat
	// menggantung suite lewat Fatalf tanpa rilis).
	var busy httpResult
	deadline := time.Now().Add(10 * time.Second)
	for {
		busy = doHTTP(t, server.Client(), http.MethodPost, server.URL+"/mcp", modernRequest(`"82"`, "server/discover", modernProtocol, "{}"), modernHTTPHeaders("server/discover", ""))
		if busy.status == http.StatusServiceUnavailable {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("status=%d want 503 body=%s", busy.status, busy.body)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if got := busy.header.Get("Retry-After"); got == "" {
		t.Fatal("503 must include Retry-After")
	}
	if code := rpcErrorCode(t, busy); code != codeInternalError {
		t.Fatalf("code=%d want %d", code, codeInternalError)
	}

	releaseBody()
	<-done
}
