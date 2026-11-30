package distributed

import (
	"context"
	"encoding/binary"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestMessageUnmarshalBinaryBoundary(t *testing.T) {
	seed := fuzzMessageSeed()
	original := append([]byte(nil), seed...)

	for i := 0; i < len(original); i++ {
		var msg Message
		if err := msg.UnmarshalBinary(original[:i]); err == nil {
			t.Fatalf("prefix of %d bytes was accepted", i)
		}
	}

	var decoded Message
	if err := decoded.UnmarshalBinary(original); err != nil {
		t.Fatalf("UnmarshalBinary(seed): %v", err)
	}
	wantRunID, wantWorkerID := decoded.RunID, decoded.WorkerID
	wantPayload := append([]byte(nil), decoded.Payload...)

	mutated := append([]byte(nil), original...)
	mutated[7] ^= 0xff
	mutated[17] ^= 0xff
	mutated[len(mutated)-len(wantPayload)] ^= 0xff
	if decoded.RunID != wantRunID || decoded.WorkerID != wantWorkerID {
		t.Fatal("decoded IDs alias the caller's input buffer")
	}
	if string(decoded.Payload) != string(wantPayload) {
		t.Fatal("decoded payload aliases the caller's input buffer")
	}

	trailing := append(append([]byte(nil), original...), 0)
	if err := (&Message{}).UnmarshalBinary(trailing); err == nil {
		t.Fatal("trailing bytes were accepted")
	}

	unknownType := append([]byte(nil), original...)
	unknownType[4] = 255
	if err := (&Message{}).UnmarshalBinary(unknownType); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("unknown message type error = %v", err)
	}

	oversized := append([]byte(nil), original...)
	binary.LittleEndian.PutUint32(oversized[len(oversized)-4:], uint32(MaxMessageSize)+1)
	before := decoded
	if err := (&decoded).UnmarshalBinary(oversized); !IsResourceLimit(err) {
		t.Fatalf("oversized payload error = %v", err)
	}
	if decoded.RunID != before.RunID || decoded.Type != before.Type {
		t.Fatal("receiver changed after rejected wire input")
	}
}

func TestNoopTransportCloseIsSafe(t *testing.T) {
	transport := NewNoopTransport(-1)
	if err := transport.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := transport.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if err := transport.Send(context.Background(), "worker", &Message{}); err == nil {
		t.Fatal("Send after Close should fail")
	}
	if _, err := transport.Recv(context.Background()); err == nil {
		t.Fatal("Recv after Close should fail")
	}

	blocked := NewNoopTransport(1)
	done := make(chan error, 1)
	go func() {
		_, err := blocked.Recv(context.Background())
		done <- err
	}()
	if err := blocked.Close(); err != nil {
		t.Fatalf("Close with blocked Recv: %v", err)
	}
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("blocked Recv returned nil after Close")
		}
	case <-time.After(time.Second):
		t.Fatal("blocked Recv did not observe Close")
	}
}

func TestMembershipRankRemappingAndDuplicates(t *testing.T) {
	world := WorldID{RunID: "run", Epoch: 1, WorldSize: 3}
	m := NewMembership(world)
	first := Identity{RunID: "run", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 1}
	second := Identity{RunID: "run", WorkerID: "w2", Rank: 1, WorldSize: 3, Epoch: 1}
	if _, err := m.Register(first); err != nil {
		t.Fatalf("Register(w1): %v", err)
	}
	if _, err := m.Register(second); err != nil {
		t.Fatalf("Register(w2): %v", err)
	}

	remapped := first
	remapped.Rank = 2
	if _, err := m.Register(remapped); err != nil {
		t.Fatalf("Register(w1 rank 2): %v", err)
	}
	if member := m.MemberByRank(0); member != nil {
		t.Fatalf("old rank still maps to %q", member.WorkerID)
	}
	if member := m.MemberByRank(2); member == nil || member.WorkerID != "w1" {
		t.Fatalf("new rank maps to %+v", member)
	}

	third := Identity{RunID: "run", WorkerID: "w3", Rank: 2, WorldSize: 3, Epoch: 1}
	if _, err := m.Register(third); err == nil {
		t.Fatal("duplicate rank was accepted")
	}
}

func TestDistributedBoundaryLimitsAndIdentity(t *testing.T) {
	limits := DefaultResourceLimits()
	if err := NewTensorLimitChecker(limits).Check(maxDistributedInt64, 4); !IsResourceLimit(err) {
		t.Fatalf("overflowing tensor size error = %v", err)
	}
	if err := NewTensorLimitChecker(limits).Check(-1, 4); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative tensor size error = %v", err)
	}
	if err := NewMessageLimitChecker(limits).Check(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil message error = %v", err)
	}

	badID := Identity{RunID: "run\n", WorkerID: "w1", Rank: 0, WorldSize: 1, Epoch: 1}
	if err := badID.Validate(); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("control character ID error = %v", err)
	}
	oversizedID := badID
	oversizedID.RunID = string(make([]byte, maxIDBytes+1))
	if err := oversizedID.Validate(); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("oversized ID error = %v", err)
	}
}

func TestCollectiveSequenceIsBounded(t *testing.T) {
	engine := NewCollectiveEngine(0, 1, DefaultResourceLimits())
	const count = 64
	sequences := make(chan uint64, count)
	var wg sync.WaitGroup
	for i := 0; i < count; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			seq, err := engine.nextSequence()
			if err != nil {
				t.Errorf("nextSequence: %v", err)
				return
			}
			sequences <- seq
		}()
	}
	wg.Wait()
	close(sequences)

	seen := make(map[uint64]bool, count)
	for seq := range sequences {
		if seen[seq] {
			t.Fatalf("duplicate sequence %d", seq)
		}
		seen[seq] = true
	}
	if len(seen) != count {
		t.Fatalf("received %d sequences, want %d", len(seen), count)
	}
	for want := uint64(1); want <= count; want++ {
		if !seen[want] {
			t.Fatalf("missing sequence %d", want)
		}
	}

	engine.nextSeq = 0
	if _, err := engine.nextSequence(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("exhausted sequence error = %v", err)
	}
}

func TestCollectiveRejectsNilTensor(t *testing.T) {
	engine := NewCollectiveEngine(0, 1, DefaultResourceLimits())
	operations := []struct {
		name string
		call func() error
	}{
		{"broadcast", func() error {
			_, err := engine.Broadcast(context.Background(), nil, 0)
			return err
		}},
		{"all_reduce", func() error {
			_, err := engine.AllReduce(context.Background(), nil)
			return err
		}},
		{"all_gather", func() error {
			_, err := engine.AllGather(context.Background(), nil)
			return err
		}},
		{"reduce_scatter", func() error {
			_, err := engine.ReduceScatter(context.Background(), nil)
			return err
		}},
	}
	for _, op := range operations {
		t.Run(op.name, func(t *testing.T) {
			if err := op.call(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("nil tensor error = %v", err)
			}
		})
	}
}

func TestWorkerLifecycleRejectsInvalidTransitions(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run", Epoch: 1, WorldSize: 3}, DefaultResourceLimits())
	id := Identity{RunID: "run", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 1}
	if err := wm.Register(id); err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := wm.Activate("w1"); err != nil {
		t.Fatalf("Activate: %v", err)
	}
	if err := wm.Activate("w1"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("second Activate error = %v", err)
	}
	hb := Heartbeat{WorkerID: "w1", Rank: 0, Epoch: 1, Timestamp: time.Now()}
	if err := wm.Heartbeat(hb); err != nil {
		t.Fatalf("Heartbeat: %v", err)
	}
	if err := wm.Leave("w1"); err != nil {
		t.Fatalf("Leave: %v", err)
	}
	if err := wm.Heartbeat(hb); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Heartbeat after Leave error = %v", err)
	}

	mismatch := id
	mismatch.WorkerID = "w2"
	mismatch.WorldSize = 4
	if err := wm.Register(mismatch); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("world size mismatch error = %v", err)
	}
}
