package gateway_test

import (
	"bufio"
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/gateway"
)

// Backend deterministik untuk proses anak worker.
type childChatBackend struct{}

func (childChatBackend) Generate(_ context.Context, _ string, _ int) (string, gateway.Usage, error) {
	return "child-answer", gateway.Usage{PromptTokens: 1, CompletionTokens: 2}, nil
}

func (childChatBackend) GenerateStream(ctx context.Context, _ string, _ int, emit func(string) error) (gateway.Usage, error) {
	for i, delta := range []string{"child-", "answer"} {
		if err := emit(delta); err != nil {
			return gateway.Usage{}, err
		}
		// Mode slow khusus rehearsal cancel T31.3: jeda antar-delta
		// yang menghormati cancellation, agar cancel klien di tengah
		// stream teramati deterministik di sisi worker.
		if i == 0 && os.Getenv("GOTORCH_GATEWAY_MP_SLOW_STREAM") == "1" {
			select {
			case <-ctx.Done():
				return gateway.Usage{}, ctx.Err()
			case <-time.After(2 * time.Second):
			}
		}
	}
	return gateway.Usage{PromptTokens: 1, CompletionTokens: 2}, nil
}

type childEmbedBackend struct{}

func (childEmbedBackend) Embed(_ context.Context, inputs []string) ([][]float64, error) {
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{1}
	}
	return out, nil
}

// TestMain: dalam mode anak (env GOTORCH_GATEWAY_MP_WORKER=1) proses ini
// menjadi server worker sungguhan di loopback port acak, mencetak
// "ADDR <addr>" ke stdout. Tanpa env, test biasa berjalan.
func TestMain(m *testing.M) {
	if os.Getenv("GOTORCH_GATEWAY_MP_WORKER") == "1" {
		listenAddr := os.Getenv("GOTORCH_GATEWAY_MP_WORKER_ADDR")
		if listenAddr == "" {
			listenAddr = "127.0.0.1:0"
		}
		ln, err := net.Listen("tcp", listenAddr)
		if err != nil {
			fmt.Fprintln(os.Stderr, "listen:", err)
			os.Exit(1)
		}
		handler, err := gateway.NewWorkerHandler(gateway.WorkerHandlerConfig{
			Chat: childChatBackend{}, Embed: childEmbedBackend{},
			// Token anak hanya untuk rehearsal lokal harness opt-in
			// (T31.2); kosong berarti handler menerima tanpa token.
			Token: os.Getenv("GOTORCH_GATEWAY_MP_WORKER_TOKEN"),
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, "handler:", err)
			os.Exit(1)
		}
		fmt.Printf("ADDR %s\n", ln.Addr().String())
		if certFile := os.Getenv("GOTORCH_GATEWAY_MP_TLS_CERT"); certFile != "" {
			cfg, err := gateway.ServerTLSConfig(certFile, os.Getenv("GOTORCH_GATEWAY_MP_TLS_KEY"), certFile)
			if err != nil {
				fmt.Fprintln(os.Stderr, "tls:", err)
				os.Exit(1)
			}
			srv := &http.Server{Handler: handler, TLSConfig: cfg}
			_ = srv.ServeTLS(ln, "", "")
			os.Exit(0)
		}
		_ = http.Serve(ln, handler)
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func startWorkerChild(t *testing.T) (addr string, cmd *exec.Cmd) {
	t.Helper()
	return startWorkerChildEnv(t, nil)
}

func startWorkerChildEnv(t *testing.T, extraEnv []string) (addr string, cmd *exec.Cmd) {
	t.Helper()
	child := exec.Command(os.Args[0], "-test.run=^$")
	child.Env = append(os.Environ(), "GOTORCH_GATEWAY_MP_WORKER=1")
	child.Env = append(child.Env, extraEnv...)
	stdout, err := child.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	child.Stderr = os.Stderr
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if child.Process != nil {
			_ = child.Process.Kill()
		}
	})
	lineCh := make(chan string, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		if scanner.Scan() {
			lineCh <- scanner.Text()
		}
	}()
	select {
	case line := <-lineCh:
		fields := strings.Fields(line)
		if len(fields) != 2 || fields[0] != "ADDR" {
			t.Fatalf("baris ready anak tidak dikenal: %q", line)
		}
		return fields[1], child
	case <-time.After(10 * time.Second):
		t.Fatal("anak worker tidak siap dalam 10 detik")
		return "", child
	}
}

func killChild(t *testing.T, cmd *exec.Cmd) {
	t.Helper()
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("kill anak: %v", err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("anak tidak mati setelah Kill")
	}
}

func mpDescriptor(workerID, platform string) gateway.CapabilityDescriptor {
	return mpDescriptorFor(workerID, platform, "demo-model", "rev-1")
}

// mpDescriptorFor adalah mpDescriptor dengan identitas model eksplisit
// untuk harness opt-in multi-host (T31.1): operator run kualifikasi
// menunjuk model fixture nyata lewat env GOTORCH_GATEWAY_WORKER_MODEL_ID
// dan GOTORCH_GATEWAY_WORKER_MODEL_REVISION.
func mpDescriptorFor(workerID, platform, modelID, modelRevision string) gateway.CapabilityDescriptor {
	return gateway.CapabilityDescriptor{
		SchemaVersion: gateway.CapabilitySchemaVersion,
		WorkerID:      workerID,
		ModelID:       modelID,
		ModelRevision: modelRevision,
		Architecture:  "test-arch",
		Tokenizer:     "test-tokenizer",
		Quantization:  "none",
		ContextLimit:  4096,
		Platform:      platform,
		MemoryBytes:   1 << 30,
		MaxConcurrent: 2,
		Tasks:         []gateway.Task{gateway.TaskChat, gateway.TaskEmbeddings},
	}
}

func newGatewayForWorker(t *testing.T, workerID, workerURL string) http.Handler {
	t.Helper()
	return newGatewayForWorkerClient(t, workerID, workerURL, nil)
}

func newGatewayForWorkerClient(t *testing.T, workerID, workerURL string, client *http.Client) http.Handler {
	t.Helper()
	verifier := gateway.VerifierFunc(func(context.Context, gateway.CapabilityDescriptor) error { return nil })
	dir, err := gateway.NewDirectory(verifier, nil, gateway.DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	platform := runtime.GOOS + "/" + runtime.GOARCH
	if _, err := dir.Register(context.Background(), "", mpDescriptor(workerID, platform)); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(context.Background(), "", workerID, "demo-model"); err != nil {
		t.Fatal(err)
	}
	executor, err := gateway.NewHTTPWorkerExecutor(workerURL, "", client)
	if err != nil {
		t.Fatal(err)
	}
	router, err := gateway.NewRouter(gateway.RouterConfig{
		Policy:    gateway.PolicyWorkersOnly,
		Directory: dir,
		Executors: map[string]gateway.WorkerExecutor{workerID: executor},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = router.Stop(ctx)
	})
	local := gateway.FuncChatBackend{GenerateFn: func(context.Context, string, int) (string, gateway.Usage, error) {
		return "local-should-not-run", gateway.Usage{}, nil
	}}
	srv, err := gateway.NewServer([]gateway.Model{{ID: "demo-model", Chat: local}}, gateway.Config{Router: router})
	if err != nil {
		t.Fatal(err)
	}
	return srv.Handler()
}

func postChat(t *testing.T, handler http.Handler, payload string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

// TestMultiprocessGatewayAndWorker menjalankan gateway dan worker sebagai
// OS process terpisah di host yang sama (loopback), membunuh worker
// (node loss), lalu membuktikan gateway tetap bounded dan sehat serta
// worker pengganti + objek gateway baru melayani lagi. Ini bukti
// multi-process, BUKAN multi-host.
func TestMultiprocessGatewayAndWorker(t *testing.T) {
	addr1, child1 := startWorkerChild(t)
	handler1 := newGatewayForWorker(t, "worker-1", "http://"+addr1)

	rec := postChat(t, handler1, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "child-answer") {
		t.Fatalf("chat lintas proses=%d %s", rec.Code, rec.Body.String())
	}
	rec = postChat(t, handler1, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}],"stream":true}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "child-") || !strings.Contains(rec.Body.String(), "[DONE]") {
		t.Fatalf("stream lintas proses=%d %s", rec.Code, rec.Body.String())
	}

	// Node loss: worker dibunuh. Request berikut gagal bounded (502),
	// gateway tetap sehat.
	killChild(t, child1)
	rec = postChat(t, handler1, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 502 {
		t.Fatalf("sesudah node loss=%d %s want 502", rec.Code, rec.Body.String())
	}
	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec = httptest.NewRecorder()
	handler1.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("healthz sesudah node loss=%d", rec.Code)
	}

	// Pengganti: proses worker baru + objek gateway/router baru
	// (restart setara-objek) langsung melayani lagi.
	addr2, _ := startWorkerChild(t)
	handler2 := newGatewayForWorker(t, "worker-2", "http://"+addr2)
	rec = postChat(t, handler2, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "child-answer") {
		t.Fatalf("chat sesudah penggantian=%d %s", rec.Code, rec.Body.String())
	}
}

// mpURLHostIsLoopback melaporkan apakah hostname URL adalah loopback
// literal (localhost atau IP loopback). Nama DNS yang ter-resolve ke
// loopback tidak diperiksa di sini; guard T31.1 menolak bentuk yang
// terbukti loopback tanpa resolusi tambahan.
func mpURLHostIsLoopback(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// TestMultihostLoopbackGuardHelper mengunci klasifikasi loopback untuk
// URL worker pada guard T31.1, tanpa butuh proses/host kedua.
func TestMultihostLoopbackGuardHelper(t *testing.T) {
	cases := []struct {
		url  string
		want bool
	}{
		{"http://127.0.0.1:18741", true},
		{"http://[::1]:18741", true},
		{"http://localhost:18741", true},
		{"http://10.10.2.94:18741", false},
		{"https://worker.example:18741", false},
		{"://bukan-url", false},
	}
	for _, tc := range cases {
		if got := mpURLHostIsLoopback(tc.url); got != tc.want {
			t.Errorf("mpURLHostIsLoopback(%q)=%v, want %v", tc.url, got, tc.want)
		}
	}
}
