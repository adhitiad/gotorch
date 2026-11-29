package distributed

import (
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestDefaultResourceLimits(t *testing.T) {
	l := DefaultResourceLimits()
	if err := l.Validate(); err != nil {
		t.Fatalf("default limits should be valid: %v", err)
	}
	if l.MaxMessageSize != 1<<20 {
		t.Fatalf("max message size = %d, want %d", l.MaxMessageSize, 1<<20)
	}
	if l.MaxWorldSize != 64 {
		t.Fatalf("max world size = %d, want %d", l.MaxWorldSize, 64)
	}
	if l.HeartbeatTimeout <= l.HeartbeatInterval {
		t.Fatalf("heartbeat timeout %v must be greater than interval %v", l.HeartbeatTimeout, l.HeartbeatInterval)
	}
}

func TestResourceLimitsValidate(t *testing.T) {
	cases := []struct {
		name string
		l    ResourceLimits
	}{
		{"zero max message size", ResourceLimits{MaxMessageSize: 0}},
		{"zero max tensor elements", ResourceLimits{MaxTensorElements: 0}},
		{"zero max tensor bytes", ResourceLimits{MaxTensorBytes: 0}},
		{"zero max world size", ResourceLimits{MaxWorldSize: 0}},
		{"zero dial timeout", ResourceLimits{DialTimeout: 0}},
		{"zero rpc timeout", ResourceLimits{RPCTimeout: 0}},
		{"zero collective timeout", ResourceLimits{CollectiveTimeout: 0}},
		{"zero heartbeat interval", ResourceLimits{HeartbeatInterval: 0}},
		{"zero heartbeat timeout", ResourceLimits{HeartbeatTimeout: 0}},
		{"heartbeat timeout <= interval", ResourceLimits{HeartbeatInterval: 10 * time.Second, HeartbeatTimeout: 5 * time.Second}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.l.Validate()
			if err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
			if !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("expected ErrInvalidArgument, got %v", err)
			}
		})
	}
}

func TestMessageLimitChecker(t *testing.T) {
	l := DefaultResourceLimits()
	checker := NewMessageLimitChecker(l)

	// Pesan kecil lulus.
	small := &Message{Payload: make([]byte, 100)}
	if err := checker.Check(small); err != nil {
		t.Fatalf("small message should pass: %v", err)
	}

	// Pesan besar gagal.
	big := &Message{Payload: make([]byte, l.MaxMessageSize+1)}
	err := checker.Check(big)
	if err == nil {
		t.Fatal("oversized message should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
}

func TestTensorLimitChecker(t *testing.T) {
	l := DefaultResourceLimits()
	checker := NewTensorLimitChecker(l)

	// Tensor kecil lulus.
	if err := checker.Check(100, 4); err != nil {
		t.Fatalf("small tensor should pass: %v", err)
	}

	// Terlalu banyak elemen gagal.
	err := checker.Check(l.MaxTensorElements+1, 4)
	if err == nil {
		t.Fatal("too many elements should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}

	// Terlalu banyak bytes gagal.
	err = checker.Check(l.MaxTensorBytes/4+1, 4)
	if err == nil {
		t.Fatal("too many bytes should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
}

func TestRankLimitChecker(t *testing.T) {
	l := DefaultResourceLimits()
	checker := NewRankLimitChecker(l)

	// Rank valid lulus.
	if err := checker.Check(0, 4); err != nil {
		t.Fatalf("valid rank should pass: %v", err)
	}
	if err := checker.Check(3, 4); err != nil {
		t.Fatalf("valid rank should pass: %v", err)
	}

	// World size terlalu besar gagal.
	err := checker.Check(0, l.MaxWorldSize+1)
	if err == nil {
		t.Fatal("oversized world size should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}

	// Rank >= world size gagal.
	if err := checker.Check(4, 4); err == nil {
		t.Fatal("rank >= world size should fail")
	}
}

func TestWorkerManagerRegister(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, ResourceLimits{
		MaxWorldSize:      2,
		MaxMessageSize:    1 << 20,
		MaxTensorElements: 1 << 20,
		MaxTensorBytes:    1 << 30,
		DialTimeout:       10 * time.Second,
		RPCTimeout:        30 * time.Second,
		CollectiveTimeout: 60 * time.Second,
		HeartbeatInterval: 5 * time.Second,
		HeartbeatTimeout:  15 * time.Second,
	})

	// Register dua worker (world size maksimal 2).
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register w1: %v", err)
	}
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w2", Rank: 1, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register w2: %v", err)
	}

	if wm.Len() != 2 {
		t.Fatalf("len = %d, want 2", wm.Len())
	}

	// Duplikat worker gagal.
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err == nil {
		t.Fatal("duplicate worker should fail")
	}

	// Duplikat rank gagal.
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w3", Rank: 0, WorldSize: 3, Epoch: 4}); err == nil {
		t.Fatal("duplicate rank should fail")
	}

	// Run ID mismatch gagal.
	if err := wm.Register(Identity{RunID: "run-b", WorkerID: "w3", Rank: 2, WorldSize: 3, Epoch: 4}); err == nil {
		t.Fatal("run ID mismatch should fail")
	}

	// Epoch mismatch gagal.
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w3", Rank: 2, WorldSize: 3, Epoch: 5}); err == nil {
		t.Fatal("epoch mismatch should fail")
	}

	// World size penuh gagal (rank 2 valid, tapi jumlah anggota sudah 2 = MaxWorldSize).
	err := wm.Register(Identity{RunID: "run-a", WorkerID: "w3", Rank: 2, WorldSize: 3, Epoch: 4})
	if err == nil {
		t.Fatal("full world size should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
}

func TestWorkerManagerActivate(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	m := wm.Member("w1")
	if m.State != MemberStateRegistered {
		t.Fatalf("state = %v, want registered", m.State)
	}

	if err := wm.Activate("w1"); err != nil {
		t.Fatalf("activate: %v", err)
	}
	m = wm.Member("w1")
	if m.State != MemberStateActive {
		t.Fatalf("state = %v, want active", m.State)
	}

	// Activate worker yang tidak ada gagal.
	if err := wm.Activate("nonexistent"); err == nil {
		t.Fatal("activate nonexistent should fail")
	}
}

func TestWorkerManagerHeartbeat(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	now := time.Now()
	if err := wm.Heartbeat(Heartbeat{
		WorkerID:  "w1",
		Rank:      0,
		Epoch:     4,
		Timestamp: now,
		Sequence:  1,
	}); err != nil {
		t.Fatalf("heartbeat: %v", err)
	}

	m := wm.Member("w1")
	if m.State != MemberStateActive {
		t.Fatalf("state = %v, want active after heartbeat", m.State)
	}
	if !m.LastSeen.Equal(now) {
		t.Fatalf("last seen = %v, want %v", m.LastSeen, now)
	}

	// Rank mismatch gagal.
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w1", Rank: 1, Epoch: 4, Timestamp: now}); err == nil {
		t.Fatal("rank mismatch should fail")
	}

	// Epoch mismatch gagal.
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w1", Rank: 0, Epoch: 5, Timestamp: now}); err == nil {
		t.Fatal("epoch mismatch should fail")
	}

	// Worker tidak terdaftar gagal.
	if err := wm.Heartbeat(Heartbeat{WorkerID: "nonexistent", Rank: 0, Epoch: 4, Timestamp: now}); err == nil {
		t.Fatal("heartbeat for unregistered worker should fail")
	}
}

func TestWorkerManagerLeave(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	if err := wm.Leave("w1"); err != nil {
		t.Fatalf("leave: %v", err)
	}

	m := wm.Member("w1")
	if m == nil {
		t.Fatal("member should still exist after leave (state=left)")
	}
	if m.State != MemberStateLeft {
		t.Fatalf("state = %v, want left", m.State)
	}
	if wm.MemberByRank(0) != nil {
		t.Fatal("member by rank should be nil after leave")
	}

	// Leave worker yang tidak ada gagal.
	if err := wm.Leave("nonexistent"); err == nil {
		t.Fatal("leave nonexistent should fail")
	}
}

func TestWorkerManagerFail(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	if err := wm.Fail("w1"); err != nil {
		t.Fatalf("fail: %v", err)
	}

	m := wm.Member("w1")
	if m.State != MemberStateFailed {
		t.Fatalf("state = %v, want failed", m.State)
	}

	// Fail worker yang tidak ada gagal.
	if err := wm.Fail("nonexistent"); err == nil {
		t.Fatal("fail nonexistent should fail")
	}
}

func TestWorkerManagerCheckStale(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w2", Rank: 1, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	// w1 aktif sekarang, w2 terakhir dilihat 20 detik yang lalu (melebihi timeout 15s).
	now := time.Now()
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w1", Rank: 0, Epoch: 4, Timestamp: now}); err != nil {
		t.Fatalf("heartbeat w1: %v", err)
	}
	if err := wm.Heartbeat(Heartbeat{WorkerID: "w2", Rank: 1, Epoch: 4, Timestamp: now.Add(-20 * time.Second)}); err != nil {
		t.Fatalf("heartbeat w2: %v", err)
	}

	stale := wm.CheckStale(now)
	if len(stale) != 1 || stale[0] != "w2" {
		t.Fatalf("stale workers = %v, want [w2]", stale)
	}

	m := wm.Member("w2")
	if m.State != MemberStateFailed {
		t.Fatalf("w2 state = %v, want failed", m.State)
	}
}

func TestWorkerManagerIsStale(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}

	now := time.Now()
	// Tidak ada heartbeat, LastSeen = JoinedAt = now. Tidak stale.
	if wm.IsStale("w1", now) {
		t.Fatal("fresh worker should not be stale")
	}
	// 20 detik kemudian > heartbeat timeout 15 detik -> stale.
	if !wm.IsStale("w1", now.Add(20*time.Second)) {
		t.Fatal("worker should be stale after 20 seconds")
	}

	// Worker yang tidak ada selalu stale.
	if !wm.IsStale("nonexistent", now) {
		t.Fatal("nonexistent worker should be stale")
	}
}

func TestWorkerManagerVersion(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())

	v1 := wm.Version()
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}
	if wm.Version() <= v1 {
		t.Fatal("version should increment after register")
	}

	v2 := wm.Version()
	if err := wm.Activate("w1"); err != nil {
		t.Fatalf("activate: %v", err)
	}
	if wm.Version() <= v2 {
		t.Fatal("version should increment after activate")
	}
}

func TestResourceLimitError(t *testing.T) {
	e := &ResourceLimitError{Limit: "test", Actual: 100, Allowed: 50}
	if e.Error() != "test limit exceeded: actual 100, allowed 50" {
		t.Fatalf("error message = %q", e.Error())
	}
}
