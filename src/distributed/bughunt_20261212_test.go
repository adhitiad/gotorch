package distributed

import (
	"testing"
	"time"
)

// Bug hunt 2026-12-12: replay heartbeat dengan sequence persis sama
// dengan heartbeat terakhir harus ditolak sebagai stale.
func TestHeartbeatRejectsEqualSequenceReplay(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-1", Epoch: 1, WorldSize: 1}, DefaultResourceLimits())
	id := Identity{RunID: "run-1", WorkerID: "w0", Rank: 0, WorldSize: 1, Epoch: 1}
	if err := wm.Register(id); err != nil {
		t.Fatal(err)
	}
	hb := Heartbeat{WorkerID: "w0", Rank: 0, Epoch: 1, Timestamp: time.Now(), Sequence: 7}
	if err := wm.Heartbeat(hb); err != nil {
		t.Fatalf("first heartbeat: %v", err)
	}
	if err := wm.Heartbeat(hb); err == nil {
		t.Fatal("replayed heartbeat with equal sequence accepted, want stale rejection")
	}
	hb.Sequence = 8
	if err := wm.Heartbeat(hb); err != nil {
		t.Fatalf("next-sequence heartbeat: %v", err)
	}
}
