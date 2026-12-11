package distributed

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// explicitTestAuthenticator adalah authenticator eksplisit untuk test mTLS:
// autentikasi kriptografik peer disediakan lapisan TLS, tetapi jalur aman
// tetap mewajibkan pemanggil mengisi Authenticator secara sadar.
type explicitTestAuthenticator struct{}

func (explicitTestAuthenticator) AuthenticatePeer(ctx context.Context, peerAddr string) (WorkerID, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	// Test authenticator ini tidak memetakan sertifikat ke WorkerID:
	// autentikasi kriptografik disediakan lapisan TLS dan binding
	// identitas per-pesan dilewati untuk ID kosong (bug-hunt D4).
	return "", nil
}

func (explicitTestAuthenticator) AuthenticateMessage(_ context.Context, msg *Message) error {
	return msg.Validate()
}

type testPKI struct {
	caFile   string
	certFile string
	keyFile  string
}

// writeMutualTLSCerts membuat CA, sertifikat leaf dengan EKU server+client,
// dan menulis ketiganya sebagai PEM.
func writeMutualTLSCerts(t *testing.T) testPKI {
	t.Helper()
	return writeMutualTLSCertsValidity(t, time.Now().Add(-time.Hour), time.Now().Add(time.Hour))
}

// writeMutualTLSCertsValidity sama seperti writeMutualTLSCerts dengan
// masa berlaku leaf yang diberikan (untuk uji expiry T31.2). CA selalu
// berlaku satu jam ke kedua arah; hanya masa leaf yang bervariasi.
func writeMutualTLSCertsValidity(t *testing.T, leafNotBefore, leafNotAfter time.Time) testPKI {
	t.Helper()
	dir := t.TempDir()

	caKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate CA key: %v", err)
	}
	caTemplate := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "gotorch-test-ca"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageDigitalSignature,
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTemplate, caTemplate, &caKey.PublicKey, caKey)
	if err != nil {
		t.Fatalf("create CA certificate: %v", err)
	}
	caCert, err := x509.ParseCertificate(caDER)
	if err != nil {
		t.Fatalf("parse CA certificate: %v", err)
	}

	leafKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate leaf key: %v", err)
	}
	leafTemplate := &x509.Certificate{
		SerialNumber: big.NewInt(2),
		Subject:      pkix.Name{CommonName: "gotorch-worker"},
		NotBefore:    leafNotBefore,
		NotAfter:     leafNotAfter,
		KeyUsage:     x509.KeyUsageKeyEncipherment | x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		DNSNames:     []string{"localhost"},
	}
	leafDER, err := x509.CreateCertificate(rand.Reader, leafTemplate, caCert, &leafKey.PublicKey, caKey)
	if err != nil {
		t.Fatalf("create leaf certificate: %v", err)
	}
	leafKeyDER, err := x509.MarshalECPrivateKey(leafKey)
	if err != nil {
		t.Fatalf("marshal leaf key: %v", err)
	}

	pki := testPKI{
		caFile:   filepath.Join(dir, "ca.pem"),
		certFile: filepath.Join(dir, "cert.pem"),
		keyFile:  filepath.Join(dir, "key.pem"),
	}
	writePEM := func(path, blockType string, data []byte) {
		t.Helper()
		if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: blockType, Bytes: data}), 0o600); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}
	writePEM(pki.caFile, "CERTIFICATE", caDER)
	writePEM(pki.certFile, "CERTIFICATE", leafDER)
	writePEM(pki.keyFile, "EC PRIVATE KEY", leafKeyDER)
	return pki
}

func mutualTLSConfig(pki testPKI) TLSConfig {
	return TLSConfig{
		Policy:     TLSPolicyRequired,
		CertFile:   pki.certFile,
		KeyFile:    pki.keyFile,
		CAFile:     pki.caFile,
		MinVersion: tls.VersionTLS12,
		MaxVersion: tls.VersionTLS13,
		ClientAuth: tls.RequireAndVerifyClientCert,
	}
}

func TestTCPTransportMutualTLSIntegration(t *testing.T) {
	pki := writeMutualTLSCerts(t)
	tlsCfg := mutualTLSConfig(pki)

	first, err := NewTCPTransport(TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", TLS: tlsCfg, Auth: explicitTestAuthenticator{}})
	if err != nil {
		t.Fatalf("NewTCPTransport w0: %v", err)
	}
	defer first.Close()
	second, err := NewTCPTransport(TCPTransportConfig{Self: "w1", Listen: "127.0.0.1:0", TLS: tlsCfg, Auth: explicitTestAuthenticator{}})
	if err != nil {
		t.Fatalf("NewTCPTransport w1: %v", err)
	}
	defer second.Close()
	if err := first.RegisterPeer("w1", second.Addr()); err != nil {
		t.Fatalf("RegisterPeer w1: %v", err)
	}
	if err := second.RegisterPeer("w0", first.Addr()); err != nil {
		t.Fatalf("RegisterPeer w0: %v", err)
	}

	msg := testTransportMessage("w0", 1, []byte("ping"))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := first.Send(ctx, "w1", msg); err != nil {
		t.Fatalf("Send over mutual TLS: %v", err)
	}
	got, err := second.Recv(ctx)
	if err != nil {
		t.Fatalf("Recv over mutual TLS: %v", err)
	}
	if string(got.Payload) != "ping" {
		t.Fatalf("payload = %q", got.Payload)
	}
}

func TestTCPTransportMutualTLSRejectsAnonymousClient(t *testing.T) {
	pki := writeMutualTLSCerts(t)
	server, err := NewTCPTransport(TCPTransportConfig{
		Self:   "w0",
		Listen: "127.0.0.1:0",
		TLS:    mutualTLSConfig(pki),
		Auth:   explicitTestAuthenticator{},
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer server.Close()

	client, err := tls.Dial("tcp", server.Addr(), &tls.Config{
		InsecureSkipVerify: true, // sengaja tidak memverifikasi server; tidak ada client cert
		MinVersion:         tls.VersionTLS12,
	})
	if err != nil {
		return // TLS 1.2 menolak langsung saat handshake
	}
	defer client.Close()
	_ = client.SetDeadline(time.Now().Add(2 * time.Second))
	_, _ = client.Write([]byte{0, 0, 0, 0})
	if _, err := client.Read(make([]byte, 1)); err == nil {
		t.Fatal("anonymous TLS client should not be served")
	} else {
		var netErr net.Error
		if errors.As(err, &netErr) && netErr.Timeout() {
			t.Fatal("server kept the anonymous TLS connection open")
		}
	}
}

func TestTLSConfigBuildSetsClientCAsAndValidatesPair(t *testing.T) {
	pki := writeMutualTLSCerts(t)
	built, err := mutualTLSConfig(pki).BuildTLSConfig()
	if err != nil {
		t.Fatalf("BuildTLSConfig: %v", err)
	}
	if built.ClientCAs == nil {
		t.Fatal("mTLS config must set ClientCAs for client certificate verification")
	}
	if built.MinVersion != tls.VersionTLS12 {
		t.Fatalf("MinVersion = %x", built.MinVersion)
	}
	if _, err := (TLSConfig{Policy: TLSPolicyRequired, CertFile: pki.certFile}).BuildTLSConfig(); err == nil {
		t.Fatal("certificate without key must be rejected")
	}
}

// rawTLSClientCertRejected dial TLS mentah dengan sertifikat klien dari
// pki (verifikasi server dilewati, InsecureSkipVerify) dan melaporkan
// error penolakan server. Sukses dial dicoba dibaca satu frame; server
// yang benar menolak sertifikat klien harus menutup koneksi, bukan
// membiarkannya menggantung (timeout = kegagalan terima).
func rawTLSClientRejected(t *testing.T, addr string, pki testPKI) error {
	t.Helper()
	cert, err := tls.LoadX509KeyPair(pki.certFile, pki.keyFile)
	if err != nil {
		t.Fatalf("muat sertifikat klien uji: %v", err)
	}
	conn, err := tls.Dial("tcp", addr, &tls.Config{
		Certificates:       []tls.Certificate{cert},
		InsecureSkipVerify: true, // hanya menguji penolakan sisi server
		MinVersion:         tls.VersionTLS12,
	})
	if err != nil {
		return err
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(3 * time.Second))
	if _, err := conn.Write([]byte{0, 0, 0, 0}); err != nil {
		return err
	}
	_, err = conn.Read(make([]byte, 1))
	if err == nil {
		return nil
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		t.Fatalf("server membiarkan koneksi sertifikat-tertolak menggantung: %v", err)
	}
	return err
}

// TestTCPTransportMTLSExpiredCertificatesRejected (T31.2): leaf
// kedaluwarsa ditolak pada kedua arah — sebagai sertifikat klien oleh
// server mTLS, dan sebagai sertifikat server oleh klien yang
// memverifikasi CA. Evidence loopback; run independent-host memakai
// langkah yang sama lewat harness multimachine.
func TestTCPTransportMTLSExpiredCertificatesRejected(t *testing.T) {
	now := time.Now()
	valid := writeMutualTLSCerts(t)
	expired := writeMutualTLSCertsValidity(t, now.Add(-2*time.Hour), now.Add(-time.Hour))

	// Arah klien: server valid menolak leaf klien kedaluwarsa.
	server, err := NewTCPTransport(TCPTransportConfig{
		Self: "w0", Listen: "127.0.0.1:0",
		TLS: mutualTLSConfig(valid), Auth: explicitTestAuthenticator{},
	})
	if err != nil {
		t.Fatalf("NewTCPTransport server valid: %v", err)
	}
	defer server.Close()
	if err := rawTLSClientRejected(t, server.Addr(), expired); err == nil {
		t.Fatal("server menerima sertifikat klien kedaluwarsa")
	}

	// Arah server: klien memverifikasi CA menolak leaf server kedaluwarsa.
	expiredServer, err := NewTCPTransport(TCPTransportConfig{
		Self: "w0", Listen: "127.0.0.1:0",
		TLS: mutualTLSConfig(expired), Auth: explicitTestAuthenticator{},
	})
	if err != nil {
		t.Fatalf("NewTCPTransport server kedaluwarsa: %v", err)
	}
	defer expiredServer.Close()
	caPEM, err := os.ReadFile(expired.caFile)
	if err != nil {
		t.Fatalf("baca CA uji: %v", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(caPEM) {
		t.Fatal("CA uji tidak dapat dimuat ke pool")
	}
	conn, err := tls.Dial("tcp", expiredServer.Addr(), &tls.Config{
		RootCAs:    pool,
		ServerName: "localhost",
		MinVersion: tls.VersionTLS12,
	})
	if err == nil {
		conn.Close()
		t.Fatal("klien menerima sertifikat server kedaluwarsa")
	}
}

// TestTCPTransportMTLSRotationAndTrustReplacement (T31.2): rotasi penuh
// (CA + leaf baru, restart kedua sisi) memulihkan layanan, dan
// kepercayaan lama ditolak setelah trust bundle diganti. Inilah
// mekanisme revokasi lapisan transport yang dinyatakan T31.0 G4 —
// TLSConfig tidak memiliki CRL/OCSP, jadi "pencabutan" pada lapisan
// ini berarti mengganti trust bundle dan restart, bukan daftar cabut.
func TestTCPTransportMTLSRotationAndTrustReplacement(t *testing.T) {
	sendPing := func(t *testing.T, clientPKI, serverPKI testPKI) error {
		t.Helper()
		server, err := NewTCPTransport(TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			TLS: mutualTLSConfig(serverPKI), Auth: explicitTestAuthenticator{},
		})
		if err != nil {
			t.Fatalf("server: %v", err)
		}
		defer server.Close()
		client, err := NewTCPTransport(TCPTransportConfig{
			Self: "w1", Listen: "127.0.0.1:0",
			TLS: mutualTLSConfig(clientPKI), Auth: explicitTestAuthenticator{},
		})
		if err != nil {
			t.Fatalf("client: %v", err)
		}
		defer client.Close()
		if err := client.RegisterPeer("w0", server.Addr()); err != nil {
			t.Fatalf("RegisterPeer: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return client.Send(ctx, "w0", testTransportMessage("w1", 1, []byte("ping")))
	}

	pkiA := writeMutualTLSCerts(t)
	pkiB := writeMutualTLSCerts(t) // CA dan leaf berbeda penuh (rotasi).

	// Sebelum rotasi: pasangan A berfungsi, B terisolasi dari A.
	if err := sendPing(t, pkiA, pkiA); err != nil {
		t.Fatalf("pasangan A sebelum rotasi: %v", err)
	}
	if err := sendPing(t, pkiA, pkiB); err == nil {
		t.Fatal("server B menerima klien bertanda CA lama A setelah trust diganti")
	}
	// Sesudah rotasi: pasangan B berfungsi.
	if err := sendPing(t, pkiB, pkiB); err != nil {
		t.Fatalf("pasangan B sesudah rotasi: %v", err)
	}
	// Dan arah sebaliknya tetap terisolasi.
	if err := sendPing(t, pkiB, pkiA); err == nil {
		t.Fatal("server A menerima klien bertanda CA baru B")
	}
}
