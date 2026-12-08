package gateway_test

import (
	"bufio"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"fmt"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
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

func (childChatBackend) GenerateStream(_ context.Context, _ string, _ int, emit func(string) error) (gateway.Usage, error) {
	for _, delta := range []string{"child-", "answer"} {
		if err := emit(delta); err != nil {
			return gateway.Usage{}, err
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
	return gateway.CapabilityDescriptor{
		SchemaVersion: gateway.CapabilitySchemaVersion,
		WorkerID:      workerID,
		ModelID:       "demo-model",
		ModelRevision: "rev-1",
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

// TestMultihostWorkerOptIn adalah harness opt-in multi-host: hanya jalan
// bila GOTORCH_GATEWAY_WORKER_URL menunjuk worker sungguhan (mis. keluar
// dari `go run ./cmd/gateway -worker -path=model.gguf -addr=<host>:port`
// di host lain, idealnya dengan TLS+mTLS). Di environment tanpa host
// kedua, test ini skip — itu bukan bukti multi-host apa pun.
func TestMultihostWorkerOptIn(t *testing.T) {
	rawURL := os.Getenv("GOTORCH_GATEWAY_WORKER_URL")
	if rawURL == "" {
		t.Skip("opt-in: set GOTORCH_GATEWAY_WORKER_URL to a worker process on another host (see gateway runbook)")
	}
	token := os.Getenv("GOTORCH_GATEWAY_WORKER_TOKEN")
	platform := os.Getenv("GOTORCH_GATEWAY_WORKER_PLATFORM")
	if platform == "" {
		platform = runtime.GOOS + "/" + runtime.GOARCH
	}
	verifier := gateway.VerifierFunc(func(context.Context, gateway.CapabilityDescriptor) error { return nil })
	dir, err := gateway.NewDirectory(verifier, nil, gateway.DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := dir.Register(context.Background(), "", mpDescriptor("remote-worker", platform)); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(context.Background(), "", "remote-worker", "demo-model"); err != nil {
		t.Fatal(err)
	}
	executor, err := gateway.NewHTTPWorkerExecutor(rawURL, token, nil)
	if err != nil {
		t.Fatal(err)
	}
	router, err := gateway.NewRouter(gateway.RouterConfig{
		Policy:    gateway.PolicyWorkersOnly,
		Directory: dir,
		Executors: map[string]gateway.WorkerExecutor{"remote-worker": executor},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = router.Stop(context.Background()) }()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	res, err := router.Execute(ctx, gateway.RouteRequest{
		ModelID: "demo-model", Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
	})
	if err != nil {
		t.Fatalf("remote worker execute: %v", err)
	}
	if res.WorkerID != "remote-worker" {
		t.Fatalf("worker=%s", res.WorkerID)
	}

	// Stream lintas host: delta harus tiba dan stream selesai sukses.
	var deltas []string
	streamReq := gateway.RouteRequest{
		ModelID: "demo-model", Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
		Emit: func(d string) error { deltas = append(deltas, d); return nil },
	}
	if _, err := router.Execute(ctx, streamReq); err != nil {
		t.Fatalf("remote worker stream: %v", err)
	}
	if len(deltas) == 0 {
		t.Fatal("remote worker stream tanpa delta")
	}

	// Embeddings lintas host: tepat satu vektor per input.
	embRes, err := router.Execute(ctx, gateway.RouteRequest{
		ModelID: "demo-model", Task: gateway.TaskEmbeddings, Inputs: []string{"ping"},
	})
	if err != nil {
		t.Fatalf("remote worker embed: %v", err)
	}
	if len(embRes.Vectors) != 1 || len(embRes.Vectors[0]) == 0 {
		t.Fatalf("remote worker embed vectors=%v", embRes.Vectors)
	}
}

// writeMPFiles menulis sertifikat self-signed yang berlaku sebagai CA,
// server, dan klien sekaligus (hanya untuk test loopback).
func writeMPFiles(t *testing.T) (certFile, keyFile string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber:          big.NewInt(7),
		Subject:               pkix.Name{CommonName: "localhost"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		BasicConstraintsValid: true,
		IsCA:                  true,
		DNSNames:              []string{"localhost"},
		IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	certFile = filepath.Join(dir, "cert.pem")
	keyFile = filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	return certFile, keyFile
}

// TestMultiprocessMTLSWorkerProcess membuktikan transport mTLS antar OS
// process di loopback: worker proses anak menyajikan TLS wajib sertifikat
// klien; gateway hanya bisa bicara dengannya lewat client ber-sertifikat.
// Ini bukti multi-process + transport security pada satu host — bukan
// bukti multi-host (lihat TestMultihostWorkerOptIn).
func TestMultiprocessMTLSWorkerProcess(t *testing.T) {
	certFile, keyFile := writeMPFiles(t)
	addr, _ := startWorkerChildEnv(t, []string{
		"GOTORCH_GATEWAY_MP_TLS_CERT=" + certFile,
		"GOTORCH_GATEWAY_MP_TLS_KEY=" + keyFile,
	})

	// HTTPClient polos (tanpa sertifikat klien terverifikasi ke CA ini)
	// harus gagal handshake.
	plain := &http.Client{Timeout: 5 * time.Second}
	if resp, err := plain.Get("https://" + addr + "/healthz"); err == nil {
		_ = resp.Body.Close()
		t.Fatal("handshake tanpa sertifikat klien harus gagal")
	}

	clientCfg, err := gateway.ClientTLSConfig(certFile, keyFile, certFile)
	if err != nil {
		t.Fatal(err)
	}
	mtlsClient := &http.Client{Transport: &http.Transport{TLSClientConfig: clientCfg}}
	handler := newGatewayForWorkerClient(t, "worker-mtls", "https://"+addr, mtlsClient)

	rec := postChat(t, handler, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "child-answer") {
		t.Fatalf("chat mTLS lintas proses=%d %s", rec.Code, rec.Body.String())
	}
	rec = postChat(t, handler, `{"model":"demo-model","messages":[{"role":"user","content":"hi"}],"stream":true}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "child-") || !strings.Contains(rec.Body.String(), "[DONE]") {
		t.Fatalf("stream mTLS lintas proses=%d %s", rec.Code, rec.Body.String())
	}
}
