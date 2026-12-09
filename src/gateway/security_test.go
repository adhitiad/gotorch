package gateway

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func mustKey(t *testing.T, id, secret, tenant string, scopes []Scope) ClientKey {
	t.Helper()
	return ClientKey{ID: id, CurrentHash: HashClientKey(secret), TenantID: tenant, Scopes: scopes}
}

func TestStaticClientAuthenticatorRotationWindows(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	auth := StaticClientAuthenticator{
		Now: clock.Now,
		Keys: []ClientKey{{
			ID:                 "key-a",
			CurrentHash:        HashClientKey("secret-new"),
			PreviousHash:       HashClientKey("secret-old"),
			PreviousValidUntil: clock.now.Add(time.Minute),
			TenantID:           "tenant-a",
			Scopes:             []Scope{ScopeChatCreate},
			ExpiresAt:          clock.now.Add(time.Hour),
		}},
	}
	ctx := context.Background()
	id, err := auth.Authenticate(ctx, "secret-new")
	if err != nil || id.TenantID != "tenant-a" || !id.HasScope(ScopeChatCreate) {
		t.Fatalf("current id=%+v err=%v", id, err)
	}
	if _, err := auth.Authenticate(ctx, "secret-old"); err != nil {
		t.Fatalf("previous dalam jendela rotasi harus valid: %v", err)
	}
	clock.Advance(2 * time.Minute)
	if _, err := auth.Authenticate(ctx, "secret-old"); !errors.Is(err, ErrClientUnauthorized) {
		t.Fatalf("previous lewat jendela err=%v", err)
	}
	if _, err := auth.Authenticate(ctx, "salah"); !errors.Is(err, ErrClientUnauthorized) {
		t.Fatalf("salah err=%v", err)
	}
	clock.Advance(time.Hour)
	if _, err := auth.Authenticate(ctx, "secret-new"); !errors.Is(err, ErrClientUnauthorized) {
		t.Fatalf("kedaluwarsa err=%v", err)
	}
}

func TestTenantLimiterTokenBucketAndConcurrency(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	limiter := newTenantLimiter(map[string]TenantQuota{
		"t1": {RatePerSecond: 1, Burst: 2, MaxConcurrent: 1},
	}, TenantQuota{}, clock.Now)

	release, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("acquire pertama harus lolos")
	}
	// MaxConcurrent=1: yang kedua ditolak selagi pertama dipegang.
	if _, _, ok := limiter.Acquire("t1"); ok {
		t.Fatal("acquire kedua harus ditolak (konkurensi)")
	}
	release()
	// Token bucket: sisa 1 token, acquire lolos, berikutnya ditolak laju.
	release2, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("acquire sesudah release harus lolos")
	}
	release2()
	if _, retryAfter, ok := limiter.Acquire("t1"); ok || retryAfter <= 0 {
		t.Fatalf("harus ditolak laju: ok=%v retry=%v", ok, retryAfter)
	}
	clock.Advance(1100 * time.Millisecond)
	release3, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("acquire sesudah refill harus lolos")
	}
	release3()
	release3()                 // idempoten: tidak boleh decrement ganda (dicek via acquire berikut)
	clock.Advance(time.Second) // isi ulang token untuk acquire pembuktian
	release4, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("release ganda merusak hitungan konkurensi")
	}
	release4()
}

func TestTenantLimiterDerivedBurstRefills(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	limiter := newTenantLimiter(nil, TenantQuota{RatePerSecond: 1}, clock.Now)

	release, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("acquire pertama harus lolos")
	}
	release()
	if _, retryAfter, ok := limiter.Acquire("t1"); ok || retryAfter <= 0 {
		t.Fatalf("burst turunan harus habis dulu: ok=%v retry=%v", ok, retryAfter)
	}
	clock.Advance(1100 * time.Millisecond)
	release2, _, ok := limiter.Acquire("t1")
	if !ok {
		t.Fatal("burst turunan harus terisi ulang oleh laju positif")
	}
	release2()
}

func TestServerClientAuthScopesTenantACLQuotaAndAudit(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	var audit []AuditEvent
	chat := &fakeChat{text: "jawaban", usage: Usage{PromptTokens: 1, CompletionTokens: 1}}
	auth := StaticClientAuthenticator{Now: clock.Now, Keys: []ClientKey{
		mustKey(t, "key-a", "secret-a", "tenant-a", []Scope{ScopeChatCreate, ScopeModelsRead}),
		mustKey(t, "key-b", "secret-b", "tenant-b", AllScopes()),
	}}
	srv, err := NewServer([]Model{
		{ID: "demo-model", Chat: chat},
		{ID: "embed-model", Embed: fakeEmbed{}},
	}, Config{
		ClientAuth: auth,
		TenantModels: map[string][]string{
			"tenant-a": {"demo-model"},
			"tenant-b": {"embed-model"},
		},
		TenantQuotas: map[string]TenantQuota{
			"tenant-a": {RatePerSecond: 0.001, Burst: 1},
		},
		AuditSink: func(ev AuditEvent) { audit = append(audit, ev) },
	})
	if err != nil {
		t.Fatal(err)
	}
	srv.now = clock.Now
	h := srv.Handler()
	bearer := func(secret string) map[string]string { return map[string]string{"Authorization": "Bearer " + secret} }

	rec := doRequest(t, h, "GET", "/healthz", "", nil)
	if rec.Code != 200 {
		t.Fatalf("healthz terbuka=%d", rec.Code)
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", nil)
	if rec.Code != 401 {
		t.Fatalf("tanpa key=%d want 401", rec.Code)
	}
	rec = doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"SECRET-PROMPT-X"}]}`, bearer("secret-a"))
	if rec.Code != 200 {
		t.Fatalf("chat tenant-a=%d %s", rec.Code, rec.Body.String())
	}
	// Kuota tenant-a: burst 1 habis, request berikut 429 + Retry-After.
	rec = doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"lagi"}]}`, bearer("secret-a"))
	if rec.Code != 429 || errorCode(t, rec) != "rate_limited" || rec.Header().Get("Retry-After") == "" {
		t.Fatalf("kuota=%d %s retry-after=%q", rec.Code, rec.Body.String(), rec.Header().Get("Retry-After"))
	}
	// Scope embeddings tidak dimiliki tenant-a.
	rec = doRequest(t, h, "POST", "/v1/embeddings", `{"model":"embed-model","input":"x"}`, bearer("secret-a"))
	if rec.Code != 403 || errorCode(t, rec) != "insufficient_scope" {
		t.Fatalf("scope=%d %s", rec.Code, rec.Body.String())
	}
	// ACL: tenant-b hanya boleh embed-model; chat demo-model ditolak 403,
	// dan daftar model hanya memuat yang diizinkan.
	rec = doRequest(t, h, "POST", "/v1/chat/completions", `{"model":"demo-model","messages":[{"role":"user","content":"hi"}]}`, bearer("secret-b"))
	if rec.Code != 403 || errorCode(t, rec) != "tenant_model_denied" {
		t.Fatalf("acl chat=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/v1/models", "", bearer("secret-b"))
	body := decodeBody(t, rec)
	data, _ := body["data"].([]any)
	if len(data) != 1 {
		t.Fatalf("models tenant-b=%v want 1", body)
	}
	rec = doRequest(t, h, "GET", "/v1/models/demo-model", "", bearer("secret-b"))
	if rec.Code != 404 {
		t.Fatalf("modelByID terACL=%d want 404", rec.Code)
	}
	rec = doRequest(t, h, "GET", "/diagnostics", "", bearer("secret-a"))
	if rec.Code != 403 {
		t.Fatalf("diagnostics tanpa scope=%d want 403", rec.Code)
	}

	raw, _ := json.Marshal(audit)
	for _, forbidden := range []string{"SECRET-PROMPT-X", "secret-a", "secret-b"} {
		if strings.Contains(string(raw), forbidden) {
			t.Fatalf("audit membocorkan %q: %s", forbidden, raw)
		}
	}
	foundOK, foundDenied := false, false
	for _, ev := range audit {
		if ev.Action == "chat.create" && ev.Outcome == "ok" && ev.TenantID == "tenant-a" {
			foundOK = true
		}
		if ev.Outcome == "denied" {
			foundDenied = true
		}
		if ev.RequestID == "" {
			t.Fatalf("audit tanpa request id: %+v", ev)
		}
	}
	if !foundOK || !foundDenied {
		t.Fatalf("audit=%+v want ada ok dan denied", audit)
	}
}

func TestWorkerUnauthorizedInjectionPaths(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1_700_000_000, 0)}
	dir := newTestDirectory(t, clock)
	ctx := context.Background()
	cases := []struct {
		name string
		fn   func() error
	}{
		{"register token kosong", func() error { _, err := dir.Register(ctx, "", goodDescriptor("worker-1")); return err }},
		{"register token worker lain", func() error { _, err := dir.Register(ctx, "tok-w2", goodDescriptor("worker-1")); return err }},
		{"heartbeat token salah", func() error { return dir.Heartbeat(ctx, "salah", "worker-1", "demo-model") }},
		{"ready token salah", func() error { return dir.MarkReady(ctx, "salah", "worker-1", "demo-model") }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.fn(); !errors.Is(err, ErrWorkerUnauthorized) {
				t.Fatalf("err=%v want unauthorized", err)
			}
		})
	}
	if len(dir.List()) != 0 {
		t.Fatalf("injeksi tidak boleh tersimpan: %+v", dir.List())
	}
}

func writeSelfSigned(t *testing.T) (certFile, keyFile string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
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
	dir := t.TempDir()
	certFile = filepath.Join(dir, "cert.pem")
	keyFile = filepath.Join(dir, "key.pem")
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatal(err)
	}
	return certFile, keyFile
}

func TestTLSMagicConfigAndMTLSHandshake(t *testing.T) {
	certFile, keyFile := writeSelfSigned(t)
	srvCfg, err := ServerTLSConfig(certFile, keyFile, "")
	if err != nil {
		t.Fatal(err)
	}
	if srvCfg.MinVersion != tls.VersionTLS12 || srvCfg.ClientAuth != tls.NoClientCert {
		t.Fatalf("server cfg min=%x clientAuth=%v", srvCfg.MinVersion, srvCfg.ClientAuth)
	}
	mtlsCfg, err := ServerTLSConfig(certFile, keyFile, certFile)
	if err != nil {
		t.Fatal(err)
	}
	if mtlsCfg.ClientAuth != tls.RequireAndVerifyClientCert {
		t.Fatalf("mtls clientAuth=%v", mtlsCfg.ClientAuth)
	}
	if _, err := ServerTLSConfig("", keyFile, ""); err == nil {
		t.Fatal("cert kosong harus ditolak")
	}

	serve := func(t *testing.T, cfg *tls.Config) (baseURL string, closeFn func()) {
		t.Helper()
		srv, err := NewServer(nil, Config{})
		if err != nil {
			t.Fatal(err)
		}
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		httpSrv := &http.Server{Handler: srv.Handler(), TLSConfig: cfg}
		go func() { _ = httpSrv.ServeTLS(ln, "", "") }()
		return "https://" + ln.Addr().String(), func() { _ = httpSrv.Close() }
	}

	// Plain TLS: client dengan CA pool bisa handshake.
	url1, close1 := serve(t, srvCfg)
	defer close1()
	pool, err := loadCertPool(certFile)
	if err != nil {
		t.Fatal(err)
	}
	client := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}}}
	resp, err := client.Get(url1 + "/healthz")
	if err != nil {
		t.Fatalf("tls get: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("tls status=%d", resp.StatusCode)
	}

	// mTLS: tanpa sertifikat klien handshake gagal; dengan sertifikat lolos.
	url2, close2 := serve(t, mtlsCfg)
	defer close2()
	plain := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}}}
	if resp, err := plain.Get(url2 + "/healthz"); err == nil {
		_ = resp.Body.Close()
		t.Fatal("mtls tanpa sertifikat klien harus gagal handshake")
	}
	clientCfg, err := ClientTLSConfig(certFile, keyFile, certFile)
	if err != nil {
		t.Fatal(err)
	}
	mtlsClient := &http.Client{Transport: &http.Transport{TLSClientConfig: clientCfg}}
	resp, err = mtlsClient.Get(url2 + "/healthz")
	if err != nil {
		t.Fatalf("mtls get: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("mtls status=%d", resp.StatusCode)
	}
}

func TestMaliciousModelIDsRejected(t *testing.T) {
	for _, id := range []string{"../evil", "https://evil.example/x", "a/b", "spasi id", ""} {
		if _, err := NewServer([]Model{{ID: id, Chat: &fakeChat{}}}, Config{}); err == nil {
			t.Fatalf("model id %q harus ditolak", id)
		}
	}
	d := goodDescriptor("worker-1")
	d.ModelRevision = "rev\njahat"
	if err := d.Validate(); err == nil {
		t.Fatal("revisi dengan newline harus ditolak")
	}
}
