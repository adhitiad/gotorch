package distributed

import (
	"errors"
	"net"
	"sync/atomic"
	"testing"
	"time"
)

type alwaysFailListener struct {
	accepts atomic.Int64
}

func (l *alwaysFailListener) Accept() (net.Conn, error) {
	l.accepts.Add(1)
	return nil, errors.New("emfile: too many open files")
}

func (l *alwaysFailListener) Close() error   { return nil }
func (l *alwaysFailListener) Addr() net.Addr { return nil }

// Regresi C6: acceptLoop berputar ketat pada error Accept persisten
// (mis. EMFILE). Dengan backoff interruptible oleh done, jumlah
// Accept dalam jendela waktu kecil dan Close tetap segera.
func TestTCPTransportAcceptLoopBackoffOnPersistentError(t *testing.T) {
	listener := &alwaysFailListener{}
	transport := &TCPTransport{
		ln:           listener,
		done:         make(chan struct{}),
		connSlots:    make(chan struct{}, 1),
		conns:        make(map[WorkerID]net.Conn),
		inboundConns: make(map[net.Conn]struct{}),
		limits:       DefaultResourceLimits(),
		tlsConfig:    nil,
		incoming:     make(chan *Message, 1),
	}
	transport.wg.Add(1)
	go transport.acceptLoop()
	time.Sleep(300 * time.Millisecond)
	closeDone := make(chan struct{})
	go func() {
		_ = transport.Close()
		close(closeDone)
	}()
	select {
	case <-closeDone:
	case <-time.After(2 * time.Second):
		t.Fatal("transport Close did not return promptly after accept errors")
	}
	if got := listener.accepts.Load(); got == 0 || got > 500 {
		t.Fatalf("accept calls in 300ms = %d, want small bounded backoff count (busy-spin suspected)", got)
	}
}
