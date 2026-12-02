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
	"math/big"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func writeTestCerts(t *testing.T) (certFile, keyFile string) {
	t.Helper()
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "gotorch-test"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageKeyEncipherment | x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		DNSNames:     []string{"localhost"},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		t.Fatalf("create cert: %v", err)
	}
	dir := t.TempDir()
	certFile = filepath.Join(dir, "cert.pem")
	keyFile = filepath.Join(dir, "key.pem")
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyDER, err := x509.MarshalECPrivateKey(priv)
	if err != nil {
		t.Fatalf("marshal key: %v", err)
	}
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatalf("write cert: %v", err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatalf("write key: %v", err)
	}
	return certFile, keyFile
}

func TestTCPTransportTLSIntegration(t *testing.T) {
	certFile, keyFile := writeTestCerts(t)
	serverTLS := TLSConfig{
		Policy:     TLSPolicyRequired,
		CertFile:   certFile,
		KeyFile:    keyFile,
		MinVersion: tls.VersionTLS12,
		MaxVersion: tls.VersionTLS13,
	}
	clientTLS := TLSConfig{
		Policy:             TLSPolicyRequired,
		MinVersion:         tls.VersionTLS12,
		MaxVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true, // self-signed test cert
	}

	// Alokasikan port
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr1 := ln.Addr().String()
	ln.Close()
	ln2, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr2 := ln2.Addr().String()
	ln2.Close()

	tr1, err := NewTCPTransport(TCPTransportConfig{
		Self:   "w0",
		Listen: addr1,
		Peers:  map[WorkerID]string{"w1": addr2},
		TLS:    serverTLS,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport w0: %v", err)
	}
	defer tr1.Close()

	tr2, err := NewTCPTransport(TCPTransportConfig{
		Self:   "w1",
		Listen: addr2,
		Peers:  map[WorkerID]string{"w0": addr1},
		TLS:    serverTLS,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport w1: %v", err)
	}
	defer tr2.Close()

	// Client side of tr1 dialing tr2 needs to trust/skip verify; easiest: use same TLS config
	// with InsecureSkipVerify for dialing by setting tlsConfig on transport is internal.
	// Instead, create transports where server has cert and client dialing uses InsecureSkipVerify.
	// For simplicity, rebuild tr1/tr2 with InsecureSkipVerify in their config for dialing.
	_ = tr1.Close()
	_ = tr2.Close()

	serverTLS.InsecureSkipVerify = true
	clientTLS.CertFile = certFile
	clientTLS.KeyFile = keyFile

	tr1, err = NewTCPTransport(TCPTransportConfig{
		Self:   "w0",
		Listen: addr1,
		Peers:  map[WorkerID]string{"w1": addr2},
		TLS:    serverTLS,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport w0: %v", err)
	}
	defer tr1.Close()

	tr2, err = NewTCPTransport(TCPTransportConfig{
		Self:   "w1",
		Listen: addr2,
		Peers:  map[WorkerID]string{"w0": addr1},
		TLS:    serverTLS,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport w1: %v", err)
	}
	defer tr2.Close()

	msg := &Message{Version: 1, Type: MsgTypeHeartbeat, RunID: "r1", WorkerID: "w0", Rank: 0, Epoch: 1, Sequence: 1, Timestamp: time.Now(), Payload: []byte("ping")}
	sendCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := tr1.Send(sendCtx, "w1", msg); err != nil {
		t.Fatalf("Send: %v", err)
	}
	recvCtx, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel2()
	got, err := tr2.Recv(recvCtx)
	if err != nil {
		t.Fatalf("Recv: %v", err)
	}
	if string(got.Payload) != "ping" {
		t.Fatalf("payload=%q", got.Payload)
	}
}
