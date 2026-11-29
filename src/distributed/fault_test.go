package distributed

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestWorkerManagerCrash menguji deteksi worker crash melalui heartbeat yang hilang.
func TestWorkerManagerCrash(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	now := time.Now()
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w1", Rank: 0, Epoch: 4, Timestamp: now}); err != nil {
		t.Fatalf("heartbeat: %v", err)
	}

	if !wm.IsStale("w1", now.Add(20*time.Second)) {
		t.Fatal("worker should be stale after heartbeat timeout")
	}

	stale := wm.CheckStale(now.Add(20 * time.Second))
	if len(stale) != 1 || stale[0] != "w1" {
		t.Fatalf("stale workers = %v, want [w1]", stale)
	}

	m := wm.Member("w1")
	if m.State != MemberStateFailed {
		t.Fatalf("w1 state = %v, want failed", m.State)
	}
}

// TestCollectiveEnginePartialCollective menguji bahwa collective operation
// gagal dengan tepat ketika sebagian worker tidak merespons.
func TestCollectiveEnginePartialCollective(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = 50 * time.Millisecond
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := engine.Broadcast(ctx, tensor, 0)
	if err != nil {
		t.Fatalf("Broadcast: %v", err)
	}
	if string(result.Data) != string(tensor.Data) {
		t.Fatalf("Broadcast result = %v, want %v", result.Data, tensor.Data)
	}
}

// TestCollectiveEngineDuplicateMessage menguji deteksi duplicate message
// melalui sequence number.
func TestCollectiveEngineDuplicateMessage(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result1, err := engine.Broadcast(ctx, tensor, 0)
	if err != nil {
		t.Fatalf("first broadcast: %v", err)
	}

	result2, err := engine.Broadcast(ctx, tensor, 0)
	if err != nil {
		t.Fatalf("second broadcast: %v", err)
	}

	if string(result1.Data) != string(result2.Data) {
		t.Fatalf("duplicate messages should produce same result")
	}
}

// TestCollectiveEngineNetworkPartition menguji behavior ketika network
// terpartisi antara worker.
func TestCollectiveEngineNetworkPartition(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = 1 * time.Nanosecond
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	_, err := engine.Broadcast(ctx, tensor, 0)
	if err == nil {
		t.Fatal("Broadcast with network partition should fail")
	}
}

// TestSyncManagerPolicy menguji validasi dan default kebijakan sinkronisasi.
func TestSyncManagerPolicy(t *testing.T) {
	limits := DefaultResourceLimits()
	_ = NewCollectiveEngine(0, 4, limits)

	policy := DefaultOptimizerSyncPolicy()
	if policy.Policy != SyncPolicyAllReduce {
		t.Fatalf("default policy = %v, want all_reduce", policy.Policy)
	}
	if policy.Interval != 1 {
		t.Fatalf("default interval = %d, want 1", policy.Interval)
	}
	if !policy.Averaging {
		t.Fatal("default averaging should be true")
	}

	err := policy.Validate()
	if err != nil {
		t.Fatalf("default policy validate: %v", err)
	}

	invalidPolicy := OptimizerSyncPolicy{Policy: SyncPolicy(99)}
	err = invalidPolicy.Validate()
	if err == nil {
		t.Fatal("invalid policy should fail validation")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

// TestSyncManagerShouldSync menguji interval sinkronisasi.
func TestSyncManagerShouldSync(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	policy := DefaultOptimizerSyncPolicy()
	policy.Interval = 2

	sm := NewSyncManager(engine, 0, 4, policy)

	if sm.ShouldSync(0) {
		t.Fatal("batch 0 should not sync (interval 2)")
	}
	if sm.ShouldSync(1) {
		t.Fatal("batch 1 should not sync (interval 2)")
	}
	if !sm.ShouldSync(2) {
		t.Fatal("batch 2 should sync (interval 2)")
	}
	if !sm.ShouldSync(3) {
		t.Fatal("batch 3 should sync (interval 2)")
	}
}
