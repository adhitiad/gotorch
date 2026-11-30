package distributed

import (
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestCollectiveTypeString(t *testing.T) {
	cases := []struct {
		c   CollectiveType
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

func TestNewCollectiveEngine(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	if engine.rank != 0 {
		t.Fatalf("rank = %d, want 0", engine.rank)
	}
	if engine.worldSize != 4 {
		t.Fatalf("worldSize = %d, want 4", engine.worldSize)
	}
}

func TestResourceLimitsValidate(t *testing.T) {
	l := DefaultResourceLimits()
	if err := l.Validate(); err != nil {
		t.Fatalf("default limits should be valid: %v", err)
	}

	if l.MaxMessageSize != 1<<20 {
		t.Fatalf("max message size = %d, want %d", l.MaxMessageSize, 1<<20)
	}
}

func TestResourceLimitsValidateErrors(t *testing.T) {
	cases := []ResourceLimits{
		{MaxMessageSize: 0},
		{MaxTensorElements: 0},
		{MaxTensorBytes: 0},
		{MaxWorldSize: 0},
		{DialTimeout: 0},
		{RPCTimeout: 0},
		{CollectiveTimeout: 0},
		{HeartbeatInterval: 0},
		{HeartbeatTimeout: 0},
		{HeartbeatInterval: 10 * time.Second, HeartbeatTimeout: 5 * time.Second},
	}
	for _, tc := range cases {
		err := tc.Validate()
		if err == nil {
			t.Fatalf("expected validation error for %+v", tc)
		}
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("expected ErrInvalidArgument, got %v", err)
		}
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
}
