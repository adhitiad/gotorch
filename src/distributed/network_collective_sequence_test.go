package distributed

import (
	"context"
	"errors"
	"testing"
	"time"
)

type scriptedTransport struct {
	msgs []*Message
	idx  int
}

func (s *scriptedTransport) Send(context.Context, WorkerID, *Message) error { return nil }
func (s *scriptedTransport) Close() error                                   { return nil }
func (s *scriptedTransport) Recv(ctx context.Context) (*Message, error) {
	if s.idx >= len(s.msgs) {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(50 * time.Millisecond):
			return nil, errors.New("scripted transport exhausted")
		}
	}
	m := s.msgs[s.idx]
	s.idx++
	return m, nil
}

func TestNetworkCollectiveNextMessageBuffersBoundedLookahead(t *testing.T) {
	workers := []WorkerID{"w0", "w1", "w2"}
	tr := &scriptedTransport{}
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: "w0", Rank: 0, WorldSize: 3, Workers: workers,
		RunID: "seq-lookahead", Epoch: 1, Limits: DefaultResourceLimits(), Transport: tr,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}

	// Simulasikan out-of-order: engine menunggu seq 2, tetapi seq 4 tiba dulu,
	// lalu seq 3, lalu seq 2. Jendela lookahead bounded harus menerima ini.
	mk := func(seq uint64) *Message {
		header := collectiveWireHeader{Op: CollectiveTypeAllReduce, Kind: collectiveMessageAck, DType: collectiveDTypeFloat64}
		return engine.message(seq, encodeCollectivePayload(header, nil))
	}
	tr.msgs = []*Message{mk(4), mk(3), mk(2)}

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()

	got, err := engine.nextMessage(ctx, 2)
	if err != nil {
		t.Fatalf("nextMessage(seq=2): %v", err)
	}
	if got.Sequence != 2 {
		t.Fatalf("sequence=%d want 2", got.Sequence)
	}

	// seq 3 dan 4 harus sudah berada di pending buffer.
	if m := engine.takePending(3); m == nil || m.Sequence != 3 {
		t.Fatalf("pending seq 3 missing")
	}
	if m := engine.takePending(4); m == nil || m.Sequence != 4 {
		t.Fatalf("pending seq 4 missing")
	}
}

func TestNetworkCollectiveNextMessageRejectsTooFarAhead(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	tr := &scriptedTransport{}
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: "w0", Rank: 0, WorldSize: 2, Workers: workers,
		RunID: "seq-too-far", Epoch: 1, Limits: DefaultResourceLimits(), Transport: tr,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	// worldSize=2 => maxAhead=16
	header := collectiveWireHeader{Op: CollectiveTypeAllReduce, Kind: collectiveMessageAck, DType: collectiveDTypeFloat64}
	tr.msgs = []*Message{engine.message(100, encodeCollectivePayload(header, nil))}

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	_, err = engine.nextMessage(ctx, 1)
	if err == nil {
		t.Fatal("sequence terlalu jauh harus ditolak")
	}
}
