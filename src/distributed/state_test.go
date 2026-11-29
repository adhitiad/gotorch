package distributed

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestMemberStateString(t *testing.T) {
	cases := []struct {
		s    MemberState
		want string
	}{
		{MemberStateInit, "init"},
		{MemberStateRegistering, "registering"},
		{MemberStateReady, "ready"},
		{MemberStateActive, "active"},
		{MemberStateShuttingDown, "shutting_down"},
		{MemberStateTerminated, "terminated"},
		{MemberState(99), "member_state(99)"},
	}
	for _, tc := range cases {
		if got := tc.s.String(); got != tc.want {
			t.Fatalf("MemberState(%d).String = %q, want %q", tc.s, got, tc.want)
		}
	}
}

func TestStateMachineTransitions(t *testing.T) {
	sm := NewStateMachine()
	if sm.State() != MemberStateInit {
		t.Fatalf("initial state = %v, want init", sm.State())
	}

	// Valid path: init -> registering -> ready -> active -> shutting_down -> terminated
	if !sm.Transition(MemberStateInit, MemberStateRegistering) {
		t.Fatal("init -> registering rejected")
	}
	if sm.State() != MemberStateRegistering {
		t.Fatalf("state = %v, want registering", sm.State())
	}
	if !sm.Transition(MemberStateRegistering, MemberStateRegistered) {
		t.Fatal("registering -> registered rejected")
	}
	if sm.State() != MemberStateRegistered {
		t.Fatalf("state = %v, want registered", sm.State())
	}
	if !sm.Transition(MemberStateRegistered, MemberStateReady) {
		t.Fatal("registered -> ready rejected")
	}
	if !sm.Transition(MemberStateReady, MemberStateActive) {
		t.Fatal("ready -> active rejected")
	}
	if !sm.Transition(MemberStateActive, MemberStateShuttingDown) {
		t.Fatal("active -> shutting_down rejected")
	}
	if !sm.Transition(MemberStateShuttingDown, MemberStateTerminated) {
		t.Fatal("shutting_down -> terminated rejected")
	}
	if sm.State() != MemberStateTerminated {
		t.Fatalf("state = %v, want terminated", sm.State())
	}

	// Invalid transitions from terminated.
	if sm.Transition(MemberStateTerminated, MemberStateInit) {
		t.Fatal("terminated -> init accepted")
	}
	if sm.Transition(MemberStateTerminated, MemberStateActive) {
		t.Fatal("terminated -> active accepted")
	}

	// Invalid from wrong current state.
	sm2 := NewStateMachine()
	if sm2.Transition(MemberStateRegistering, MemberStateReady) {
		t.Fatal("transition from wrong current state accepted")
	}
}

func TestCanTransition(t *testing.T) {
	if !CanTransition(MemberStateInit, MemberStateRegistering) {
		t.Fatal("init -> registering should be allowed")
	}
	if CanTransition(MemberStateInit, MemberStateActive) {
		t.Fatal("init -> active should not be allowed")
	}
	if CanTransition(MemberStateTerminated, MemberStateInit) {
		t.Fatal("terminated -> init should not be allowed")
	}
}

func TestMembershipLifecycle(t *testing.T) {
	worldID := WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}
	m := NewMembership(worldID)

	if m.WorldID() != worldID {
		t.Fatalf("world ID = %v, want %v", m.WorldID(), worldID)
	}
	if m.Len() != 0 {
		t.Fatalf("len = %d, want 0", m.Len())
	}
	if m.IsComplete() {
		t.Fatal("empty membership should not be complete")
	}

	// Register members.
	_, err := m.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4})
	if err != nil {
		t.Fatalf("register w1: %v", err)
	}
	_, err = m.Register(Identity{RunID: "run-a", WorkerID: "w2", Rank: 1, WorldSize: 3, Epoch: 4})
	if err != nil {
		t.Fatalf("register w2: %v", err)
	}
	_, err = m.Register(Identity{RunID: "run-a", WorkerID: "w3", Rank: 2, WorldSize: 3, Epoch: 4})
	if err != nil {
		t.Fatalf("register w3: %v", err)
	}

	if m.Len() != 3 {
		t.Fatalf("len = %d, want 3", m.Len())
	}
	if !m.IsComplete() {
		t.Fatal("full membership should be complete")
	}

	// Re-registering same worker is idempotent.
	isNew, err := m.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4})
	if err != nil {
		t.Fatalf("re-register w1: %v", err)
	}
	if isNew {
		t.Fatal("re-register should return false (not new)")
	}
	if m.Len() != 3 {
		t.Fatalf("len after re-register = %d, want 3", m.Len())
	}

	// Run ID mismatch rejected.
	_, err = m.Register(Identity{RunID: "run-b", WorkerID: "w4", Rank: 0, WorldSize: 3, Epoch: 4})
	if err == nil {
		t.Fatal("run ID mismatch accepted")
	}
	if !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("expected ErrInvalidDistributedID, got %v", err)
	}

	// Epoch mismatch rejected.
	_, err = m.Register(Identity{RunID: "run-a", WorkerID: "w4", Rank: 0, WorldSize: 3, Epoch: 5})
	if err == nil {
		t.Fatal("epoch mismatch accepted")
	}

	// Invalid rank rejected.
	_, err = m.Register(Identity{RunID: "run-a", WorkerID: "w4", Rank: 5, WorldSize: 3, Epoch: 4})
	if err == nil {
		t.Fatal("invalid rank accepted")
	}

	// Member lookup.
	w1 := m.Member("w1")
	if w1 == nil {
		t.Fatal("w1 not found")
	}
	if w1.Rank != 0 {
		t.Fatalf("w1 rank = %d, want 0", w1.Rank)
	}
	if m.MemberByRank(1) == nil {
		t.Fatal("rank 1 not found")
	}
	if m.MemberByRank(99) != nil {
		t.Fatal("rank 99 should not be found")
	}

	// Set state.
	if !m.SetState("w1", MemberStateActive) {
		t.Fatal("set state w1 failed")
	}
	w1 = m.Member("w1")
	if w1.State != MemberStateActive {
		t.Fatalf("w1 state = %v, want active", w1.State)
	}
	if m.SetState("nonexistent", MemberStateActive) {
		t.Fatal("set state nonexistent accepted")
	}

	// Leave.
	if !m.Leave("w2") {
		t.Fatal("leave w2 failed")
	}
	if m.Len() != 2 {
		t.Fatalf("len after leave = %d, want 2", m.Len())
	}
	if m.Member("w2") != nil {
		t.Fatal("w2 should not exist after leave")
	}
	if m.IsComplete() {
		t.Fatal("incomplete membership should not be complete")
	}
	if m.Leave("nonexistent") {
		t.Fatal("leave nonexistent accepted")
	}

	// Snapshot.
	snapshot := m.Snapshot()
	if len(snapshot) != 2 {
		t.Fatalf("snapshot len = %d, want 2", len(snapshot))
	}

	// Version increments on changes.
	v1 := m.Version()
	m.SetState("w1", MemberStateShuttingDown)
	if m.Version() <= v1 {
		t.Fatal("version should increment on state change")
	}
}

func TestMembershipSetWorldEpoch(t *testing.T) {
	m := NewMembership(WorldID{RunID: "run-a", Epoch: 1})
	_, _ = m.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 1, Epoch: 1})

	m.SetWorldEpoch(5)
	if m.WorldID().Epoch != 5 {
		t.Fatalf("epoch = %d, want 5", m.WorldID().Epoch)
	}
	w1 := m.Member("w1")
	if w1.Epoch != 5 {
		t.Fatalf("w1 epoch = %d, want 5", w1.Epoch)
	}
	if w1.State != MemberStateReady {
		t.Fatalf("w1 state = %v, want ready after epoch change", w1.State)
	}
}

func TestMessageValidate(t *testing.T) {
	msg := &Message{
		Version:   1,
		Type:      MsgTypeRegister,
		RunID:     "run-a",
		WorkerID:  "w1",
		Rank:      0,
		Epoch:     4,
		Sequence:  1,
		Timestamp: time.Now(),
		Payload:   []byte("hello"),
	}
	if err := msg.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}

	// Invalid version.
	msg2 := &Message{Version: 2, Type: MsgTypeRegister, RunID: "run-a", WorkerID: "w1"}
	if err := msg2.Validate(); err == nil {
		t.Fatal("invalid version accepted")
	}

	// Empty run ID.
	msg3 := &Message{Version: 1, Type: MsgTypeRegister, RunID: "", WorkerID: "w1"}
	if err := msg3.Validate(); err == nil {
		t.Fatal("empty run ID accepted")
	}

	// Zero type.
	msg4 := &Message{Version: 1, Type: 0, RunID: "run-a", WorkerID: "w1"}
	if err := msg4.Validate(); err == nil {
		t.Fatal("zero type accepted")
	}

	// Payload too large.
	msg5 := &Message{Version: 1, Type: MsgTypeRegister, RunID: "run-a", WorkerID: "w1", Payload: make([]byte, MaxMessageSize+1)}
	if err := msg5.Validate(); err == nil {
		t.Fatal("oversized payload accepted")
	}
}

func TestMessageMarshalUnmarshal(t *testing.T) {
	original := &Message{
		Version:   1,
		Type:      MsgTypeCollective,
		RunID:     "run-a",
		WorkerID:  "w1",
		Rank:      1,
		Epoch:     4,
		Sequence:  42,
		Timestamp: time.Unix(1000, 0),
		Payload:   []byte("collective payload"),
	}

	data, err := original.MarshalBinary()
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Message
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if decoded.Version != original.Version {
		t.Fatalf("version = %d, want %d", decoded.Version, original.Version)
	}
	if decoded.Type != original.Type {
		t.Fatalf("type = %v, want %v", decoded.Type, original.Type)
	}
	if decoded.RunID != original.RunID {
		t.Fatalf("run ID = %q, want %q", decoded.RunID, original.RunID)
	}
	if decoded.WorkerID != original.WorkerID {
		t.Fatalf("worker ID = %q, want %q", decoded.WorkerID, original.WorkerID)
	}
	if decoded.Rank != original.Rank {
		t.Fatalf("rank = %d, want %d", decoded.Rank, original.Rank)
	}
	if decoded.Epoch != original.Epoch {
		t.Fatalf("epoch = %d, want %d", decoded.Epoch, original.Epoch)
	}
	if decoded.Sequence != original.Sequence {
		t.Fatalf("sequence = %d, want %d", decoded.Sequence, original.Sequence)
	}
	if !decoded.Timestamp.Equal(original.Timestamp) {
		t.Fatalf("timestamp = %v, want %v", decoded.Timestamp, original.Timestamp)
	}
	if string(decoded.Payload) != string(original.Payload) {
		t.Fatalf("payload = %q, want %q", decoded.Payload, original.Payload)
	}
}

func TestMessageUnmarshalTruncated(t *testing.T) {
	var msg Message
	if err := msg.UnmarshalBinary([]byte{1, 2, 3}); err == nil {
		t.Fatal("short data accepted")
	}
}

func TestNoopAuthenticator(t *testing.T) {
	auth := NoopAuthenticator{}
	workerID, err := auth.AuthenticatePeer(context.Background(), "addr-1")
	if err != nil {
		t.Fatalf("authenticate peer: %v", err)
	}
	if workerID != "addr-1" {
		t.Fatalf("worker ID = %q, want addr-1", workerID)
	}

	msg := &Message{Version: 1, Type: MsgTypeRegister, RunID: "run-a", WorkerID: "w1"}
	if err := auth.AuthenticateMessage(context.Background(), msg); err != nil {
		t.Fatalf("authenticate message: %v", err)
	}
}

func TestNoopTransport(t *testing.T) {
	transport := NewNoopTransport(4)

	// Send and recv.
	msg := &Message{Version: 1, Type: MsgTypeHeartbeat, RunID: "run-a", WorkerID: "w1"}
	ctx := context.Background()
	if err := transport.Send(ctx, "w2", msg); err != nil {
		t.Fatalf("send: %v", err)
	}
	received, err := transport.Recv(ctx)
	if err != nil {
		t.Fatalf("recv: %v", err)
	}
	if received.Type != MsgTypeHeartbeat {
		t.Fatalf("received type = %v, want heartbeat", received.Type)
	}

	// Close.
	if err := transport.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	if err := transport.Close(); err != nil {
		t.Fatalf("second close should be idempotent: %v", err)
	}

	// Send after close rejected.
	if err := transport.Send(ctx, "w2", msg); err == nil {
		t.Fatal("send after close accepted")
	}
	// Recv after close rejected.
	if _, err := transport.Recv(ctx); err == nil {
		t.Fatal("recv after close accepted")
	}
}

func TestCollectiveTypeString(t *testing.T) {
	cases := []struct {
		c    CollectiveType
		want string
	}{
		{CollectiveTypeBroadcast, "broadcast"},
		{CollectiveTypeAllReduce, "all_reduce"},
		{CollectiveTypeAllGather, "all_gather"},
		{CollectiveTypeReduceScatter, "reduce_scatter"},
		{CollectiveType(99), "collective(99)"},
	}
	for _, tc := range cases {
		if got := tc.c.String(); got != tc.want {
			t.Fatalf("CollectiveType(%d).String = %q, want %q", tc.c, got, tc.want)
		}
	}
}
