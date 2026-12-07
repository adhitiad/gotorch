package distributed

import (
	"bytes"
	"context"
	"crypto/tls"
	"errors"
	"io"
	"net"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func testTransportMessage(sender WorkerID, sequence uint64, payload []byte) *Message {
	return &Message{
		Version:   1,
		Type:      MsgTypeHeartbeat,
		RunID:     "run-1",
		WorkerID:  sender,
		Rank:      0,
		Epoch:     1,
		Sequence:  sequence,
		Timestamp: time.Now(),
		Payload:   payload,
	}
}

func reserveLoopbackAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve address: %v", err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatalf("close reserved listener: %v", err)
	}
	return addr
}

func TestTCPTransportRetriesTransientDialFailure(t *testing.T) {
	addr := reserveLoopbackAddr(t)
	transport, err := NewTCPTransport(TCPTransportConfig{
		Self:          "w0",
		Listen:        "127.0.0.1:0",
		Peers:         map[WorkerID]string{"w1": addr},
		AllowInsecure: true,
		Retry: RetryPolicy{
			MaxAttempts:    6,
			InitialBackoff: 100 * time.Millisecond,
			MaxBackoff:     100 * time.Millisecond,
			Multiplier:     1,
		},
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	ready := make(chan net.Listener, 1)
	go func() {
		time.Sleep(150 * time.Millisecond)
		ln, listenErr := net.Listen("tcp", addr)
		if listenErr == nil {
			ready <- ln
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := transport.Send(ctx, "w1", testTransportMessage("w0", 1, []byte("retry"))); err != nil {
		t.Fatalf("Send should succeed after retry: %v", err)
	}

	select {
	case ln := <-ready:
		ln.Close()
	case <-time.After(time.Second):
		t.Fatal("listener goroutine did not start")
	}
}

func TestTCPTransportDoesNotRetryUnknownPeer(t *testing.T) {
	transport, err := NewTCPTransport(TCPTransportConfig{
		Self:          "w0",
		Listen:        "127.0.0.1:0",
		AllowInsecure: true,
		Retry: RetryPolicy{
			MaxAttempts:    6,
			InitialBackoff: 500 * time.Millisecond,
			MaxBackoff:     500 * time.Millisecond,
			Multiplier:     1,
		},
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	start := time.Now()
	err = transport.Send(context.Background(), "missing", testTransportMessage("w0", 1, nil))
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
	if elapsed := time.Since(start); elapsed > 250*time.Millisecond {
		t.Fatalf("unknown peer must not be retried, took %s", elapsed)
	}
}

func TestTCPTransportConcurrentSendFramesStayIntact(t *testing.T) {
	receiver, err := NewTCPTransport(TCPTransportConfig{Self: "w1", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		t.Fatalf("receiver: %v", err)
	}
	defer receiver.Close()
	sender, err := NewTCPTransport(TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		t.Fatalf("sender: %v", err)
	}
	defer sender.Close()
	if err := sender.RegisterPeer("w1", receiver.Addr()); err != nil {
		t.Fatalf("RegisterPeer: %v", err)
	}

	const senders = 2
	const perSender = 40
	payload := bytes.Repeat([]byte{0x7f}, 16*1024)
	var wg sync.WaitGroup
	errCh := make(chan error, senders)
	for s := 0; s < senders; s++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < perSender; i++ {
				msg := testTransportMessage("w0", uint64(id*perSender+i), payload)
				if sendErr := sender.Send(context.Background(), "w1", msg); sendErr != nil {
					errCh <- sendErr
					return
				}
			}
		}(s)
	}
	wg.Wait()
	close(errCh)
	for sendErr := range errCh {
		t.Fatalf("Send: %v", sendErr)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	seen := make(map[uint64]struct{}, senders*perSender)
	for i := 0; i < senders*perSender; i++ {
		msg, recvErr := receiver.Recv(ctx)
		if recvErr != nil {
			t.Fatalf("Recv %d: %v", i, recvErr)
		}
		if len(msg.Payload) != len(payload) || msg.Payload[0] != 0x7f || msg.Payload[len(msg.Payload)-1] != 0x7f {
			t.Fatalf("message %d corrupted: len=%d", i, len(msg.Payload))
		}
		if _, duplicate := seen[msg.Sequence]; duplicate {
			t.Fatalf("duplicate sequence %d", msg.Sequence)
		}
		seen[msg.Sequence] = struct{}{}
	}
}

func TestTCPTransportBoundsInboundConnections(t *testing.T) {
	transport, err := NewTCPTransport(TCPTransportConfig{
		Self:                  "w0",
		Listen:                "127.0.0.1:0",
		MaxInboundConnections: 1,
		AllowInsecure:         true,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	first, err := net.Dial("tcp", transport.Addr())
	if err != nil {
		t.Fatalf("dial first: %v", err)
	}
	defer first.Close()
	time.Sleep(50 * time.Millisecond)

	second, err := net.Dial("tcp", transport.Addr())
	if err != nil {
		t.Fatalf("dial second: %v", err)
	}
	defer second.Close()
	_ = second.SetReadDeadline(time.Now().Add(2 * time.Second))
	if _, err := io.ReadFull(second, make([]byte, 4)); err == nil {
		t.Fatal("expected excess inbound connection to be closed")
	}

	_ = first.SetReadDeadline(time.Now().Add(150 * time.Millisecond))
	_, err = io.ReadFull(first, make([]byte, 4))
	var netErr net.Error
	if !errors.As(err, &netErr) || !netErr.Timeout() {
		t.Fatalf("first connection should stay open, got %v", err)
	}
}

func TestTCPTransportUsesConfiguredDialTimeout(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.DialTimeout = 200 * time.Millisecond
	transport, err := NewTCPTransport(TCPTransportConfig{
		Self:          "w0",
		Listen:        "127.0.0.1:0",
		Peers:         map[WorkerID]string{"blackhole": "192.0.2.1:81"},
		Limits:        limits,
		Retry:         RetryPolicy{MaxAttempts: 1},
		AllowInsecure: true,
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	start := time.Now()
	if err := transport.Send(ctx, "blackhole", testTransportMessage("w0", 1, nil)); err == nil {
		t.Fatal("expected dial failure")
	}
	if elapsed := time.Since(start); elapsed > 3*time.Second {
		t.Fatalf("configured dial timeout not applied, elapsed %s", elapsed)
	}
}

func TestTCPTransportRejectsInvalidConfig(t *testing.T) {
	if _, err := NewTCPTransport(TCPTransportConfig{
		Self:                  "w0",
		Listen:                "127.0.0.1:0",
		MaxInboundConnections: -1,
		AllowInsecure:         true,
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative inbound limit: expected ErrInvalidArgument, got %v", err)
	}
	if _, err := NewTCPTransport(TCPTransportConfig{
		Self:          "w0",
		Listen:        "127.0.0.1:0",
		Retry:         RetryPolicy{MaxAttempts: 2, Jitter: 2},
		AllowInsecure: true,
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid jitter: expected ErrInvalidArgument, got %v", err)
	}
}

func TestTCPTransportRequiresSecureConfig(t *testing.T) {
	cases := []struct {
		name string
		cfg  TCPTransportConfig
	}{
		{"plaintext", TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0"}},
		{"tls optional", TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			TLS: TLSConfig{Policy: TLSPolicyOptional},
		}},
		{"tls one-way", TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			TLS: TLSConfig{Policy: TLSPolicyRequired, MinVersion: tls.VersionTLS12},
		}},
		{"secure without authenticator", TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			TLS: TLSConfig{Policy: TLSPolicyRequired, MinVersion: tls.VersionTLS12, ClientAuth: tls.RequireAndVerifyClientCert, CertFile: "cert.pem", KeyFile: "key.pem", CAFile: "ca.pem"},
		}},
		{"secure with noop authenticator", TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			Auth: NoopAuthenticator{},
			TLS:  TLSConfig{Policy: TLSPolicyRequired, MinVersion: tls.VersionTLS12, ClientAuth: tls.RequireAndVerifyClientCert, CertFile: "cert.pem", KeyFile: "key.pem", CAFile: "ca.pem"},
		}},
		{"secure with old TLS version", TCPTransportConfig{
			Self: "w0", Listen: "127.0.0.1:0",
			Auth: explicitTestAuthenticator{},
			TLS:  TLSConfig{Policy: TLSPolicyRequired, MinVersion: tls.VersionTLS10, ClientAuth: tls.RequireAndVerifyClientCert, CertFile: "cert.pem", KeyFile: "key.pem", CAFile: "ca.pem"},
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewTCPTransport(tc.cfg); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("expected ErrInvalidArgument, got %v", err)
			}
		})
	}
}

func TestNormalizeTransportRetryDefaults(t *testing.T) {
	policy, err := normalizeTransportRetry(RetryPolicy{})
	if err != nil {
		t.Fatalf("normalize zero: %v", err)
	}
	if policy != DefaultRetryPolicy() {
		t.Fatalf("zero policy = %+v, want default", policy)
	}
	policy, err = normalizeTransportRetry(RetryPolicy{MaxAttempts: 1})
	if err != nil {
		t.Fatalf("normalize single attempt: %v", err)
	}
	if policy.MaxAttempts != 1 || policy.InitialBackoff <= 0 {
		t.Fatalf("single attempt policy = %+v", policy)
	}
}
