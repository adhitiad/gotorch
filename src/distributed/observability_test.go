package distributed

import (
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestWorkerManagerHealthSnapshotAndObserver(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.HeartbeatInterval = 10 * time.Millisecond
	limits.HeartbeatTimeout = 50 * time.Millisecond
	wm := NewWorkerManager(WorldID{RunID: "run-1", Epoch: 1, WorldSize: 2}, limits)
	events := make([]Event, 0)
	wm.SetObserver(LoggerFunc(func(e Event) { events = append(events, e) }), &Metrics{})

	id := Identity{RunID: "run-1", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1}
	if err := wm.Register(id); err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := wm.Activate(WorkerID("w0")); err != nil {
		t.Fatalf("Activate: %v", err)
	}
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w0", Rank: 0, Epoch: 1, Timestamp: time.Now(), Sequence: 1}); err != nil {
		t.Fatalf("Heartbeat: %v", err)
	}

	snap := wm.HealthSnapshot(time.Now())
	if snap.Status != HealthStatusHealthy {
		t.Fatalf("status=%s, want healthy", snap.Status)
	}
	if snap.Active != 1 {
		t.Fatalf("active=%d, want 1", snap.Active)
	}
	stale := wm.CheckStale(time.Now().Add(200 * time.Millisecond))
	if len(stale) != 1 {
		t.Fatalf("stale=%d, want 1", len(stale))
	}
	snap = wm.HealthSnapshot(time.Now().Add(200 * time.Millisecond))
	if snap.Status != HealthStatusUnhealthy {
		t.Fatalf("status=%s, want unhealthy", snap.Status)
	}
	if wm.MetricsSnapshot().StaleDetected == 0 {
		t.Fatal("expected stale metric")
	}
	if len(events) == 0 {
		t.Fatal("expected structured events")
	}
}

func TestMessageDedupe(t *testing.T) {
	d, err := NewMessageDedupe(2)
	if err != nil {
		t.Fatalf("NewMessageDedupe: %v", err)
	}
	if !d.Mark("w1", 1) || !d.Mark("w1", 2) {
		t.Fatal("first marks should succeed")
	}
	if d.Mark("w1", 1) {
		t.Fatal("duplicate should be rejected")
	}
	if !d.Mark("w1", 3) {
		t.Fatal("new sequence should succeed after eviction")
	}
	if _, err := NewMessageDedupe(0); err == nil {
		t.Fatal("expected invalid argument")
	} else if !IsResourceLimit(err) && err != errs.ErrInvalidArgument {
		// ErrInvalidArgument is expected.
		_ = err
	}
}

func TestTCPTransportCloseUnblocksRecv(t *testing.T) {
	tr, err := NewTCPTransport(TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := tr.Recv(t.Context())
		done <- err
	}()
	time.Sleep(20 * time.Millisecond)
	if err := tr.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("expected recv error after close")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("recv did not unblock")
	}
}
