// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"context"
	"errors"
	"sync"
	"time"
)

// Authenticator authenticates a peer before any message is accepted.
// Authentication is mandatory for all remote worker control paths.
type Authenticator interface {
	// AuthenticatePeer verifies the peer's identity during connection setup.
	// Returns the authenticated WorkerID and an error if authentication fails.
	AuthenticatePeer(ctx context.Context, peerAddr string) (WorkerID, error)
	// AuthenticateMessage verifies that a received message is authentic and
	// has not been tampered with. Returns an error if the message is invalid.
	AuthenticateMessage(ctx context.Context, msg *Message) error
}

// NoopAuthenticator is an authenticator that accepts all peers.
// Only for single-process/local testing where network is not used.
type NoopAuthenticator struct{}

// AuthenticatePeer accepts any peer.
func (NoopAuthenticator) AuthenticatePeer(ctx context.Context, peerAddr string) (WorkerID, error) {
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	return WorkerID(peerAddr), nil
}

// AuthenticateMessage accepts any message.
func (NoopAuthenticator) AuthenticateMessage(ctx context.Context, msg *Message) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return msg.Validate()
}

// Transport is the secure communication channel between distributed workers.
// All remote worker control paths must be authenticated.
type Transport interface {
	// Send sends a message to a target worker. Returns an error if the send
	// fails or times out. Bounded payloads are enforced.
	Send(ctx context.Context, target WorkerID, msg *Message) error
	// Recv receives the next message from any peer. Blocks until a message
	// is available or the context is cancelled.
	Recv(ctx context.Context) (*Message, error)
	// Close closes the transport and releases all resources.
	Close() error
}

// NoopTransport is a transport that stores messages in memory for testing.
// It does not send over the network; local operations remain network-free.
type NoopTransport struct {
	mu       sync.Mutex
	messages chan *Message
	done     chan struct{}
	closed   bool
}

// NewNoopTransport creates an in-memory transport for testing.
func NewNoopTransport(bufferSize int) *NoopTransport {
	if bufferSize < 0 {
		bufferSize = 0
	}
	return &NoopTransport{
		messages: make(chan *Message, bufferSize),
		done:     make(chan struct{}),
	}
}

// Send queues a message for the target worker (ignores target in noop mode).
func (t *NoopTransport) Send(ctx context.Context, target WorkerID, msg *Message) error {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return errors.New("transport is closed")
	}
	t.mu.Unlock()

	select {
	case t.messages <- msg:
		return nil
	case <-t.done:
		return errors.New("transport is closed")
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Recv receives the next queued message.
func (t *NoopTransport) Recv(ctx context.Context) (*Message, error) {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil, errors.New("transport is closed")
	}
	t.mu.Unlock()

	select {
	case msg := <-t.messages:
		return msg, nil
	case <-t.done:
		return nil, errors.New("transport is closed")
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Close closes the transport.
func (t *NoopTransport) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	t.closed = true
	close(t.done)
	return nil
}

// DefaultDialTimeout is the default timeout for establishing a connection.
const DefaultDialTimeout = 10 * time.Second

// DefaultRPCTimeout is the default timeout for a request-response RPC.
const DefaultRPCTimeout = 30 * time.Second
