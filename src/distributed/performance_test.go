package distributed

import (
	"fmt"
	"testing"
	"time"
)

// TestWorkerFailureDetectionLatency mengukur berapa lama CheckStale membutuhkan
// waktu untuk menandai worker yang berhenti mengirim heartbeat. Detection
// latency bergantung pada HeartbeatTimeout dan interval polling pemanggil.
func TestWorkerFailureDetectionLatency(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.HeartbeatInterval = 20 * time.Millisecond
	limits.HeartbeatTimeout = 80 * time.Millisecond

	manager := NewWorkerManager(WorldID{RunID: "failure-run", Epoch: 1, WorldSize: 2}, limits)
	for rank := uint32(0); rank < 2; rank++ {
		identity := Identity{
			RunID:     "failure-run",
			WorkerID:  fmt.Sprintf("w%d", rank),
			Rank:      rank,
			WorldSize: 2,
			Epoch:     1,
		}
		if err := manager.Register(identity); err != nil {
			t.Fatalf("Register rank %d: %v", rank, err)
		}
		if err := manager.Activate(WorkerID(identity.WorkerID)); err != nil {
			t.Fatalf("Activate rank %d: %v", rank, err)
		}
	}

	started := time.Now()
	deadline := started.Add(2 * time.Second)
	for {
		stale := manager.CheckStale(time.Now())
		if containsWorker(stale, "w1") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("worker w1 tidak terdeteksi mati sebelum deadline")
		}
		time.Sleep(2 * time.Millisecond)
	}
	elapsed := time.Since(started)
	if elapsed < limits.HeartbeatTimeout/2 {
		t.Fatalf("deteksi terlalu cepat: %s < %s", elapsed, limits.HeartbeatTimeout/2)
	}
	if elapsed > limits.HeartbeatTimeout+2*time.Second {
		t.Fatalf("deteksi terlalu lambat: %s > %s", elapsed, limits.HeartbeatTimeout+2*time.Second)
	}
	if member := manager.Member("w1"); member == nil || member.State != MemberStateFailed {
		t.Fatalf("state w1 = %v, want failed", member)
	}
	t.Logf("failure detection latency=%s heartbeat_timeout=%s", elapsed, limits.HeartbeatTimeout)
}

func containsWorker(workers []WorkerID, target WorkerID) bool {
	for _, worker := range workers {
		if worker == target {
			return true
		}
	}
	return false
}
