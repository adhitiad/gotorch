//go:build stress

package memory

import (
	"context"
	"os"
	"strconv"
	"testing"
)

func stressIterations(t *testing.T) int {
	t.Helper()
	raw := os.Getenv("GOTORCH_STRESS_ITERATIONS")
	if raw == "" {
		return 1000
	}
	iterations, err := strconv.Atoi(raw)
	if err != nil || iterations < 1 {
		t.Fatalf("GOTORCH_STRESS_ITERATIONS must be a positive integer, got %q", raw)
	}
	return iterations
}

func TestStressPoolChurn(t *testing.T) {
	iterations := stressIterations(t)
	const cacheLimit = int64(1 << 20)
	pool, err := NewPool(PoolConfig{MaxCachedBytes: cacheLimit, MaxTotalBytes: 4 << 20})
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	ctx := context.Background()

	for index := 0; index < iterations; index++ {
		first, err := pool.Allocate(ctx, 1024)
		if err != nil {
			t.Fatalf("Allocate at %d: %v", index, err)
		}
		second, err := first.Retain()
		if err != nil {
			t.Fatalf("Retain at %d: %v", index, err)
		}
		if index%2 == 0 {
			err = first.Release()
		} else {
			err = second.Release()
		}
		if err != nil {
			t.Fatalf("first Release at %d: %v", index, err)
		}
		if index%2 == 0 {
			err = second.Release()
		} else {
			err = first.Release()
		}
		if err != nil {
			t.Fatalf("second Release at %d: %v", index, err)
		}

		stats := pool.Stats()
		if stats.ActiveBuffers != 0 || stats.ActiveBytes != 0 {
			t.Fatalf("active state at %d: %+v", index, stats)
		}
		if stats.CachedBytes > cacheLimit {
			t.Fatalf("cache limit exceeded at %d: %+v", index, stats)
		}
	}

	if err := pool.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	stats := pool.Stats()
	if !stats.Closed || stats.ActiveBuffers != 0 || stats.CachedBuffers != 0 || stats.CachedBytes != 0 {
		t.Fatalf("pool did not return to a clean closed state: %+v", stats)
	}
}

func TestStressArenaResetChurn(t *testing.T) {
	iterations := stressIterations(t)
	arena, err := NewArena(64 << 10)
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	ctx := context.Background()

	for index := 0; index < iterations; index++ {
		handle, err := arena.Allocate(ctx, 256)
		if err != nil {
			t.Fatalf("Allocate at %d: %v", index, err)
		}
		if err := handle.Release(); err != nil {
			t.Fatalf("Release at %d: %v", index, err)
		}
		if err := arena.Reset(); err != nil {
			t.Fatalf("Reset at %d: %v", index, err)
		}
		stats := arena.Stats()
		if stats.Active != 0 || stats.ActiveBytes != 0 || stats.Used != 0 {
			t.Fatalf("arena retained live state at %d: %+v", index, stats)
		}
	}

	if err := arena.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if stats := arena.Stats(); !stats.Closed || stats.Active != 0 || stats.ActiveBytes != 0 {
		t.Fatalf("arena did not close cleanly: %+v", stats)
	}
}
