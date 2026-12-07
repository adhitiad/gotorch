package distributed

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

type pendingStubTransport struct {
	messages []*Message
	index    int
}

func (t *pendingStubTransport) Send(_ context.Context, _ WorkerID, _ *Message) error {
	return nil
}

func (t *pendingStubTransport) Recv(_ context.Context) (*Message, error) {
	if t.index >= len(t.messages) {
		return nil, errors.New("stub transport exhausted")
	}
	msg := t.messages[t.index]
	t.index++
	return msg, nil
}

func (t *pendingStubTransport) Close() error { return nil }

// TestNextMessagePendingBufferBounded memastikan pesan sequence masa depan
// tidak dapat menumbuhkan buffer pending tanpa batas: byte cap jendela
// lookahead menolak pesan yang melampaui batas.
func TestNextMessagePendingBufferBounded(t *testing.T) {
	payload := make([]byte, 1000)
	engine := &NetworkCollectiveEngine{
		cfg: NetworkCollectiveConfig{
			WorldSize: 2,
			Limits:    ResourceLimits{MaxTensorBytes: 100},
		},
		transport: &pendingStubTransport{messages: []*Message{
			{Sequence: 1, Payload: payload},
			{Sequence: 1, Payload: payload},
		}},
		pending: make(map[uint64][]*Message),
	}
	// seq yang diminta 0; kedua pesan berada di masa depan.
	_, err := engine.nextMessage(context.Background(), 0)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected ErrResourceExhausted, got %v", err)
	}
	if got := engine.takePending(1); got == nil {
		t.Fatal("first future message should remain pending after rejection of the second")
	}
	engine.recvMu.Lock()
	remaining := engine.pendingBytes
	engine.recvMu.Unlock()
	if remaining != 0 {
		t.Fatalf("pendingBytes after take = %d, want 0", remaining)
	}
}
