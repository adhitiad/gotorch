package fleet_test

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
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/identity"
)

func qualTestCerts(t *testing.T) (tls.Certificate, tls.Certificate, *x509.CertPool) {
	t.Helper()
	caKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	caTemplate := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "fleet-qual-ca"},
		NotBefore: now.Add(-time.Hour), NotAfter: now.Add(24 * time.Hour),
		IsCA: true, KeyUsage: x509.KeyUsageCertSign, BasicConstraintsValid: true,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTemplate, caTemplate, &caKey.PublicKey, caKey)
	if err != nil {
		t.Fatal(err)
	}
	caCert, err := x509.ParseCertificate(caDER)
	if err != nil {
		t.Fatal(err)
	}
	pool := x509.NewCertPool()
	pool.AppendCertsFromPEM(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER}))
	sign := func(serial int64, dnsNames []string, ips []net.IP, usage x509.ExtKeyUsage) tls.Certificate {
		key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		template := &x509.Certificate{
			SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: "fleet-qual"},
			NotBefore: now.Add(-time.Hour), NotAfter: now.Add(24 * time.Hour),
			KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{usage},
			DNSNames: dnsNames, IPAddresses: ips,
		}
		der, err := x509.CreateCertificate(rand.Reader, template, caCert, &key.PublicKey, caKey)
		if err != nil {
			t.Fatal(err)
		}
		keyDER, err := x509.MarshalECPrivateKey(key)
		if err != nil {
			t.Fatal(err)
		}
		pair, err := tls.X509KeyPair(
			pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
			pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}),
		)
		if err != nil {
			t.Fatal(err)
		}
		return pair
	}
	serverCert := sign(2, []string{"localhost"}, []net.IP{net.ParseIP("127.0.0.1")}, x509.ExtKeyUsageServerAuth)
	clientCert := sign(3, nil, nil, x509.ExtKeyUsageClientAuth)
	return serverCert, clientCert, pool
}

func TestQualificationMTLSClientCertRequired(t *testing.T) {
	f := setupControlFixture(t)
	serverCert, clientCert, caPool := qualTestCerts(t)

	server := httptest.NewUnstartedServer(f.plane.Handler())
	server.TLS = &tls.Config{
		Certificates: []tls.Certificate{serverCert},
		ClientAuth:   tls.RequireAndVerifyClientCert,
		ClientCAs:    caPool,
		MinVersion:   tls.VersionTLS12,
	}
	server.StartTLS()
	defer server.Close()

	workersURL := server.URL + "/fleet/v1/clusters/cluster-a/workers"
	withCert := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{
		Certificates: []tls.Certificate{clientCert}, RootCAs: caPool, MinVersion: tls.VersionTLS12,
	}}}
	req, _ := http.NewRequest("GET", workersURL, nil)
	req.Header.Set("Authorization", "Bearer "+f.token("operator"))
	resp, err := withCert.Do(req)
	if err != nil {
		t.Fatalf("klien bersertifikat ditolak: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("klien bersertifikat harus 200, got %d", resp.StatusCode)
	}

	withoutCert := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{
		RootCAs: caPool, MinVersion: tls.VersionTLS12,
	}}}
	req, _ = http.NewRequest("GET", workersURL, nil)
	req.Header.Set("Authorization", "Bearer "+f.token("operator"))
	if _, err := withoutCert.Do(req); err == nil {
		t.Fatal("klien tanpa sertifikat harus gagal handshake mTLS")
	}
}

func TestQualificationRevocationAndOversizeBody(t *testing.T) {
	ctx := context.Background()
	f := setupControlFixture(t)
	records := f.plane.Credentials.(interface {
		Records() []credential.Credential
	}).Records()
	var operatorID string
	for _, record := range records {
		if record.SubjectID == "operator-1" {
			operatorID = record.ID
		}
	}
	manager := f.plane.Credentials.(credential.Manager)
	if err := manager.Revoke(ctx, operatorID); err != nil {
		t.Fatal(err)
	}
	status, _ := f.do(t, "GET", "/fleet/v1/clusters/cluster-a/workers", f.token("operator"), nil)
	if status != http.StatusUnauthorized {
		t.Fatalf("credential operator yang dicabut harus 401, got %d", status)
	}

	// Badan >1MiB ditolak handler sebelum parse (saturasi terbatas).
	oversize := strings.NewReader(strings.Repeat("x", (1<<20)+16))
	req, _ := http.NewRequest("PUT", f.server.URL+"/fleet/v1/clusters/cluster-a/desired", oversize)
	req.Header.Set("Authorization", "Bearer "+f.token("inspect-only"))
	resp, err := f.server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	// inspect-only token ditolak di auth (403) sebelum body dibaca
	// penuh pada sebagian jalur; yang penting bukan 200. Gunakan
	// operator untuk bukti 413 yang sebenarnya.
	if resp.StatusCode == 200 {
		t.Fatal("body oversize tidak boleh sukses")
	}
	freshOperator, err := manager.Issue(ctx, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "operator-2", Kind: credential.KindService,
		WorkerID: "operator-2",
		Actions:  []authz.Action{fleet.ActionFleetInspect, fleet.ActionFleetConfigure},
		TTL:      time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	oversizeDesired := validDesired()
	oversizeDesired.Generation = 99
	oversizeDesired.Groups[0].Revision.ConfigRevision = strings.Repeat("a", (1<<20)+16)
	oversizeRaw, _ := json.Marshal(oversizeDesired)
	req, _ = http.NewRequest("PUT", f.server.URL+"/fleet/v1/clusters/cluster-a/desired", strings.NewReader(string(oversizeRaw)))
	req.Header.Set("Authorization", "Bearer "+freshOperator.Secret())
	resp2, err := f.server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp2.Body.Close()
	if resp2.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("body >1MiB dengan operator valid harus 413, got %d", resp2.StatusCode)
	}
}

func TestQualificationControllerRestartBoundedRecovery(t *testing.T) {
	ctx := context.Background()
	f := setupControlFixture(t)
	_ = enrollWorkerViaAPI(t, f)
	manifest := validDeploymentManifest()
	status, raw := f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/deployments", f.token("operator"), map[string]any{
		"manifest": manifest,
		"reports":  []fleet.CapabilityReport{validReport(f.clock.Now())},
	})
	if status != 200 {
		t.Fatalf("deploy pra-restart: %d %s", status, raw)
	}

	// Restart controller: layanan baru di atas DesiredStore dan
	// credential manager yang sama (mensimulasikan store durable dan
	// secret manager eksternal yang selamat dari restart).
	provider := f.plane.Credentials.(credential.Manager)
	enrollments2, err := fleet.NewEnrollmentService(provider, f.store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
		WorkerTTL:    time.Hour, Now: f.clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	deployments2, err := fleet.NewDeploymentService(f.store, fleet.DeploymentOptions{
		AllowUnsigned: true, Now: f.clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	plane2, err := fleet.NewControlPlane(fleet.ControlPlane{
		Credentials: provider, Store: f.store,
		Enrollments: enrollments2, Deployments: deployments2, Now: f.clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	server2 := httptest.NewServer(plane2.Handler())
	defer server2.Close()

	do2 := func(method, path, token string, body any) (int, []byte) {
		var reader io.Reader
		if body != nil {
			rawBody, _ := json.Marshal(body)
			reader = strings.NewReader(string(rawBody))
		}
		req, _ := http.NewRequest(method, server2.URL+path, reader)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		resp, err := server2.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		rawResp, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, rawResp
	}

	// Desired state (termasuk revisi deployment pra-restart) selamat.
	status, raw = do2("GET", "/fleet/v1/clusters/cluster-a/desired", f.token("operator"), nil)
	if status != 200 {
		t.Fatalf("desired pasca-restart: %d %s", status, raw)
	}
	if decodeMap(t, raw)["generation"] != float64(4) {
		t.Fatalf("generation desired harus selamat: %s", raw)
	}
	// Record enrollment dan deployment in-memory hilang (batas terdokumentasi).
	status, raw = do2("GET", "/fleet/v1/clusters/cluster-a/workers", f.token("operator"), nil)
	if status != 200 || string(raw) != "[]\n" {
		t.Fatalf("enrollment pasca-restart harus kosong: %d %s", status, raw)
	}
	status, _ = do2("GET", "/fleet/v1/clusters/cluster-a/groups/inference/deployment", f.token("operator"), nil)
	if status != http.StatusNotFound {
		t.Fatalf("deployment record pasca-restart harus 404 (batas in-memory), got %d", status)
	}
	// Re-enrollment dengan bootstrap yang masih ada di provider bekerja
	// pada generation desired saat ini (4, bukan 3 pra-deploy).
	restartConfig := validBootstrapConfig()
	restartConfig.ExpectedGeneration = 4
	status, raw = do2("POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/enroll", f.token("operator"), map[string]any{
		"request_id":       "req-restart",
		"config":           restartConfig,
		"bootstrap_secret": f.token("bootstrap"),
	})
	if status != 200 {
		t.Fatalf("re-enroll pasca-restart: %d %s", status, raw)
	}
	_ = ctx
}
