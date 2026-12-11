package gateway_test

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/gateway"
)

// TestMultihostWorkerOptIn adalah harness opt-in multi-host: hanya jalan
// bila GOTORCH_GATEWAY_WORKER_URL menunjuk worker sungguhan (mis. keluar
// dari `go run ./cmd/gateway -worker -path=model.gguf -addr=<host>:port`
// di host lain, idealnya dengan TLS+mTLS). Di environment tanpa host
// kedua, test ini skip — itu bukan bukti multi-host apa pun.
//
// T31.1: URL loopback ditolak (fail-closed) kecuali
// GOTORCH_GATEWAY_ALLOW_LOOPBACK=1 untuk rehearsal lokal eksplisit, yang
// hasilnya bukan bukti kualifikasi. Client mTLS memakai env
// GOTORCH_GATEWAY_WORKER_TLS_CERT/_KEY/_CA bila diisi; registrasi
// direktori memakai token worker sebagai kredensial bila token diisi;
// GOTORCH_GATEWAY_WORKER_MODEL_REVISION mengaktifkan
// PinnedRevisionVerifier terhadap descriptor harness (rev-1/demo-model
// hanya untuk fixture harness — untuk model nyata, descriptor dan pin
// adalah milik komposisi aplikasi).
func TestMultihostWorkerOptIn(t *testing.T) {
	rawURL := os.Getenv("GOTORCH_GATEWAY_WORKER_URL")
	if rawURL == "" {
		t.Skip("opt-in: set GOTORCH_GATEWAY_WORKER_URL to a worker process on another host (see gateway runbook)")
	}
	if mpURLHostIsLoopback(rawURL) && os.Getenv("GOTORCH_GATEWAY_ALLOW_LOOPBACK") != "1" {
		t.Fatalf("URL worker %q adalah loopback; run kualifikasi T31 wajib host fisik terpisah (set GOTORCH_GATEWAY_ALLOW_LOOPBACK=1 hanya untuk rehearsal lokal, bukan bukti kualifikasi)", rawURL)
	}
	token := os.Getenv("GOTORCH_GATEWAY_WORKER_TOKEN")
	platform := os.Getenv("GOTORCH_GATEWAY_WORKER_PLATFORM")
	if platform == "" {
		platform = runtime.GOOS + "/" + runtime.GOARCH
	}
	modelID := os.Getenv("GOTORCH_GATEWAY_WORKER_MODEL_ID")
	if modelID == "" {
		modelID = "demo-model"
	}
	modelRevision := os.Getenv("GOTORCH_GATEWAY_WORKER_MODEL_REVISION")
	if modelRevision == "" {
		modelRevision = "rev-1"
	}
	var verifier gateway.Verifier
	if os.Getenv("GOTORCH_GATEWAY_WORKER_MODEL_REVISION") != "" {
		verifier = gateway.PinnedRevisionVerifier{Revisions: map[string]string{modelID: modelRevision}}
	} else {
		t.Log("PERINGATAN: GOTORCH_GATEWAY_WORKER_MODEL_REVISION kosong — verifier harness selalu-lolos; run ini BUKAN bukti kualifikasi T31.3")
		verifier = gateway.VerifierFunc(func(context.Context, gateway.CapabilityDescriptor) error { return nil })
	}
	var auth gateway.WorkerAuthenticator
	if token != "" {
		auth = gateway.StaticTokenAuthenticator{Tokens: map[string]gateway.WorkerIdentity{
			token: {ID: "remote-worker"},
		}}
	}
	dir, err := gateway.NewDirectory(verifier, auth, gateway.DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := dir.Register(context.Background(), token, mpDescriptorFor("remote-worker", platform, modelID, modelRevision)); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(context.Background(), token, "remote-worker", modelID); err != nil {
		t.Fatal(err)
	}
	var httpClient *http.Client
	tlsCert := os.Getenv("GOTORCH_GATEWAY_WORKER_TLS_CERT")
	tlsKey := os.Getenv("GOTORCH_GATEWAY_WORKER_TLS_KEY")
	tlsCA := os.Getenv("GOTORCH_GATEWAY_WORKER_TLS_CA")
	if tlsCert != "" || tlsKey != "" || tlsCA != "" {
		tlsCfg, err := gateway.ClientTLSConfig(tlsCert, tlsKey, tlsCA)
		if err != nil {
			t.Fatalf("ClientTLSConfig: %v", err)
		}
		httpClient = &http.Client{Transport: &http.Transport{TLSClientConfig: tlsCfg}}
		t.Log("client TLS/mTLS worker aktif dari env GOTORCH_GATEWAY_WORKER_TLS_*")
	} else {
		t.Log("PERINGATAN: client TLS tidak dikonfigurasi (GOTORCH_GATEWAY_WORKER_TLS_*) — run plaintext/http BUKAN bukti kualifikasi T31.2")
	}
	executor, err := gateway.NewHTTPWorkerExecutor(rawURL, token, httpClient)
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

	// Deadline total harness untuk model nyata di host jauh; request
	// per langkah tetap dibatasi MaxTokens dan handler worker.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	// GW_MEASURE (T31.6): durasi per operasi untuk dikumpulkan per
	// trial; tidak memuat prompt/output/token.
	chatStart := time.Now()
	res, err := router.Execute(ctx, gateway.RouteRequest{
		ModelID: modelID, Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
	})
	if err != nil {
		t.Fatalf("remote worker execute: %v", err)
	}
	t.Logf("GW_MEASURE op=chat duration_ms=%.3f worker=%s attempts=%d text_bytes=%d", float64(time.Since(chatStart))/float64(time.Millisecond), res.WorkerID, res.Attempts, len(res.Text))
	if res.WorkerID != "remote-worker" {
		t.Fatalf("worker=%s", res.WorkerID)
	}

	// Stream lintas host: delta harus tiba dan stream selesai sukses.
	var deltas []string
	streamReq := gateway.RouteRequest{
		ModelID: modelID, Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
		Emit: func(d string) error { deltas = append(deltas, d); return nil },
	}
	streamStart := time.Now()
	if _, err := router.Execute(ctx, streamReq); err != nil {
		t.Fatalf("remote worker stream: %v", err)
	}
	streamBytes := 0
	for _, d := range deltas {
		streamBytes += len(d)
	}
	t.Logf("GW_MEASURE op=stream duration_ms=%.3f deltas=%d stream_bytes=%d", float64(time.Since(streamStart))/float64(time.Millisecond), len(deltas), streamBytes)
	if len(deltas) == 0 {
		t.Fatal("remote worker stream tanpa delta")
	}

	// Cancel di tengah stream (T31.3): klien membatalkan setelah delta
	// pertama; request tidak boleh dilaporkan sukses dan worker harus
	// tetap dapat melayani request berikut (slot/constraint dilepas).
	// MaxTokens besar memberi jendela cancel pada model nyata; worker
	// anak test memakai mode slow deterministik pada rehearsal.
	cancelCtx, cancelRun := context.WithCancel(ctx)
	cancelDeltas := 0
	_, err = router.Execute(cancelCtx, gateway.RouteRequest{
		ModelID: modelID, Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 64,
		Emit: func(string) error {
			cancelDeltas++
			cancelRun()
			return nil
		},
	})
	cancelRun()
	if err == nil {
		t.Fatalf("stream yang dibatalkan klien dilaporkan sukses (deltas=%d)", cancelDeltas)
	}
	if cancelDeltas == 0 {
		t.Log("PERINGATAN: cancel berlaku sebelum delta pertama tiba; propagasi tetap terbukti dari error, ulangi run bila ingin bukti setelah delta")
	}

	// Embeddings lintas host: tepat satu vektor per input.
	embStart := time.Now()
	embRes, err := router.Execute(ctx, gateway.RouteRequest{
		ModelID: modelID, Task: gateway.TaskEmbeddings, Inputs: []string{"ping"},
	})
	t.Logf("GW_MEASURE op=embeddings duration_ms=%.3f vectors=%d", float64(time.Since(embStart))/float64(time.Millisecond), len(embRes.Vectors))
	if err != nil {
		t.Fatalf("remote worker embed: %v", err)
	}
	if len(embRes.Vectors) != 1 || len(embRes.Vectors[0]) == 0 {
		t.Fatalf("remote worker embed vectors=%v", embRes.Vectors)
	}

	// Negatif capability/revision matching sebelum dispatch (T31.3):
	// model tak dikenal tidak pernah dispatch dan errornya tidak
	// membocorkan token; revisi salah ditolak verifier pin saat
	// registrasi bila pin env aktif; platform descriptor yang tidak
	// cocok dengan platform request membuat worker tak eligible.
	if _, err := router.Execute(ctx, gateway.RouteRequest{
		ModelID: "model-tidak-ada-t31", Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
	}); !errors.Is(err, gateway.ErrNoEligibleWorker) {
		t.Fatalf("model tak dikenal: err=%v, want ErrNoEligibleWorker", err)
	} else if token != "" && strings.Contains(err.Error(), token) {
		t.Fatal("error model tak dikenal membocorkan token worker")
	}
	if os.Getenv("GOTORCH_GATEWAY_WORKER_MODEL_REVISION") != "" {
		if _, err := dir.Register(ctx, token, mpDescriptorFor("remote-worker", platform, modelID, modelRevision+"-salah")); err == nil {
			t.Fatal("registrasi dengan revisi salah diterima verifier pin")
		}
	}
	{
		mismatchPlatform := "linux/arm64"
		localPlatform := runtime.GOOS + "/" + runtime.GOARCH
		if localPlatform == mismatchPlatform {
			mismatchPlatform = "windows/amd64"
		}
		mDir, err := gateway.NewDirectory(verifier, auth, gateway.DirectoryOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := mDir.Register(ctx, token, mpDescriptorFor("remote-worker", mismatchPlatform, modelID, modelRevision)); err != nil {
			t.Fatal(err)
		}
		if err := mDir.MarkReady(ctx, token, "remote-worker", modelID); err != nil {
			t.Fatal(err)
		}
		mRouter, err := gateway.NewRouter(gateway.RouterConfig{
			Policy:    gateway.PolicyWorkersOnly,
			Directory: mDir,
			Executors: map[string]gateway.WorkerExecutor{"remote-worker": executor},
		})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = mRouter.Stop(context.Background()) }()
		if _, err := mRouter.Execute(ctx, gateway.RouteRequest{
			ModelID: modelID, Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8, Platform: localPlatform,
		}); !errors.Is(err, gateway.ErrNoEligibleWorker) {
			t.Fatalf("platform tak cocok: err=%v, want ErrNoEligibleWorker (tidak boleh dispatch)", err)
		}
	}

	// Langkah negatif T31.2 (hanya bila token worker dikonfigurasi):
	// registrasi salah kredensial, token valid untuk WorkerID lain,
	// dan task dengan token executor salah semuanya harus ditolak.
	// String token salah di sini bukan secret apa pun.
	negCtx, negCancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer negCancel()
	if token == "" {
		t.Log("PERINGATAN: token worker kosong — langkah negatif T31.2 dilewati; run ini BUKAN bukti kualifikasi")
		return
	}
	if _, err := dir.Register(negCtx, "token-salah-bukan-secret-nyata", mpDescriptorFor("evil-worker", platform, modelID, modelRevision)); err == nil {
		t.Fatal("registrasi dengan kredensial salah diterima direktori")
	}
	if _, err := dir.Register(negCtx, token, mpDescriptorFor("evil-worker", platform, modelID, modelRevision)); err == nil {
		t.Fatal("registrasi token valid untuk WorkerID lain diterima (binding identitas lemah)")
	}
	badExec, err := gateway.NewHTTPWorkerExecutor(rawURL, "token-salah-bukan-secret-nyata", httpClient)
	if err != nil {
		t.Fatal(err)
	}
	badDir, err := gateway.NewDirectory(verifier, auth, gateway.DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := badDir.Register(negCtx, token, mpDescriptorFor("remote-worker", platform, modelID, modelRevision)); err != nil {
		t.Fatal(err)
	}
	if err := badDir.MarkReady(negCtx, token, "remote-worker", modelID); err != nil {
		t.Fatal(err)
	}
	badRouter, err := gateway.NewRouter(gateway.RouterConfig{
		Policy:    gateway.PolicyWorkersOnly,
		Directory: badDir,
		Executors: map[string]gateway.WorkerExecutor{"remote-worker": badExec},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = badRouter.Stop(context.Background()) }()
	_, err = badRouter.Execute(negCtx, gateway.RouteRequest{
		ModelID: modelID, Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
	})
	if err == nil {
		t.Fatal("chat dengan token worker salah berhasil; otorisasi task tidak ditegakkan worker remote")
	}
	if !errors.Is(err, gateway.ErrWorkerUnavailable) {
		t.Fatalf("chat token salah: err=%v, want ErrWorkerUnavailable", err)
	}
	if strings.Contains(err.Error(), "token-salah-bukan-secret-nyata") || strings.Contains(err.Error(), token) {
		t.Fatalf("error chat token salah membocorkan kredensial: %v", err)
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
