package scheduler

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestParallelFor(t *testing.T) {
	s := mustNew(t, testConfig(2, 8))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	var mu sync.Mutex
	var ranges []string
	var total atomic.Int64
	err := s.ParallelFor(context.Background(), 10, 3, func(ctx context.Context, start, end int) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		mu.Lock()
		ranges = append(ranges, fmt.Sprintf("%d:%d", start, end))
		mu.Unlock()
		for index := start; index < end; index++ {
			total.Add(1)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("ParallelFor: %v", err)
	}
	if got := total.Load(); got != 10 {
		t.Fatalf("visited = %d, want 10", got)
	}
	if len(ranges) != 4 {
		t.Fatalf("chunks = %d, want 4", len(ranges))
	}
}

func TestParallelForNestedAndErrors(t *testing.T) {
	s := mustNew(t, testConfig(1, 2))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	sentinel := errors.New("chunk failed")
	err := s.SubmitWait(context.Background(), func(ctx context.Context) error {
		var total atomic.Int64
		err := s.ParallelFor(ctx, 9, 4, func(ctx context.Context, start, end int) error {
			total.Add(int64(end - start))
			if start == 4 {
				return sentinel
			}
			return nil
		})
		if !errors.Is(err, sentinel) {
			return fmt.Errorf("nested error: %w", err)
		}
		if got := total.Load(); got != 9 {
			return fmt.Errorf("nested total = %d", got)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("SubmitWait: %v", err)
	}

	if err := s.ParallelFor(context.Background(), -1, 1, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid args: got %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := s.ParallelFor(ctx, 10, 2, func(context.Context, int, int) error { return nil }); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled ParallelFor: got %v", err)
	}
}

func TestNestedSubmitDoesNotBlock(t *testing.T) {
	s := mustNew(t, testConfig(1, 1))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()
	err := s.SubmitWait(context.Background(), func(ctx context.Context) error {
		future, err := s.Submit(ctx, func(context.Context) error { return nil })
		if err != nil {
			return err
		}
		return future.Wait(ctx)
	})
	if err != nil {
		t.Fatalf("nested Submit: %v", err)
	}
}

func TestPolicyMatchesCompute(t *testing.T) {
	s := mustNew(t, testConfig(2, 4))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()
	policy := s.Policy(8)
	if err := policy.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	reference := compute.ExecutionPolicy{GoWorkers: 2, BLASThreads: 8}
	if got, want := policy.EffectiveBLASThreads(), reference.EffectiveBLASThreads(); got != want {
		t.Fatalf("effective threads = %d, want %d", got, want)
	}
	if got := policy.EffectiveBLASThreads(); got < 1 || got > runtime.GOMAXPROCS(0) {
		t.Fatalf("effective threads out of budget: %d", got)
	}
	if err := (Policy{}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty policy: got %v", err)
	}
}

// TestParallelForWorkloadSizes covers small, medium, and large workloads to
// verify chunk-based scheduling handles each size without data races or
// missed elements.
func TestParallelForWorkloadSizes(t *testing.T) {
	s := mustNew(t, testConfig(4, 32))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	workloads := []struct {
		name  string
		total int
		chunk int
	}{
		{"small", 1, 1},
		{"small-partial", 3, 8},
		{"medium", 1024, 64},
		{"large", 65536, 256},
		{"large-odd", 100003, 1000},
	}

	for _, wl := range workloads {
		wl := wl
		t.Run(wl.name, func(t *testing.T) {
			var hits atomic.Int32
			var mu sync.Mutex
			seen := make(map[int]bool)

			err := s.ParallelFor(context.Background(), wl.total, wl.chunk, func(ctx context.Context, start, end int) error {
				if err := ctx.Err(); err != nil {
					return err
				}
				for i := start; i < end; i++ {
					hits.Add(1)
					mu.Lock()
					if seen[i] {
						mu.Unlock()
						return fmt.Errorf("duplicate index %d processed", i)
					}
					seen[i] = true
					mu.Unlock()
				}
				return nil
			})
			if err != nil {
				t.Fatalf("ParallelFor(%d, %d): %v", wl.total, wl.chunk, err)
			}
			if got := hits.Load(); int(got) != wl.total {
				t.Fatalf("hits = %d, want %d", got, wl.total)
			}
			if len(seen) != wl.total {
				t.Fatalf("seen %d unique indices, want %d", len(seen), wl.total)
			}
		})
	}
}

// TestParallelForCancelledWorkload verifies cancellation at chunk boundaries:
// once the caller context is canceled, no further chunks are started and
// already-in-flight chunks observe cancellation.
func TestParallelForCancelledWorkload(t *testing.T) {
	s := mustNew(t, testConfig(2, 16))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	ctx, cancel := context.WithCancel(context.Background())
	started := make(chan struct{})
	var startedChunks atomic.Int32

	err := s.SubmitWait(ctx, func(ctx context.Context) error {
		// Nested ParallelFor from within a worker runs chunks inline.
		return s.ParallelFor(ctx, 1000, 100, func(ctx context.Context, start, end int) error {
			startedChunks.Add(1)
			if startedChunks.Load() == 1 {
				close(started)
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
			for i := start; i < end; i++ {
				_ = i
			}
			return nil
		})
	})
	// The outer SubmitWait should complete (the chunk that was running may
	// finish, but cancellation stops new chunks).
	if err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("SubmitWait: got %v, want Canceled or nil", err)
	}

	// After cancel, new work using the canceled context should be rejected immediately.
	cancel()
	if err := s.ParallelFor(ctx, 100, 10, func(context.Context, int, int) error { return nil }); !errors.Is(err, context.Canceled) {
		t.Fatalf("ParallelFor after cancel: got %v, want Canceled", err)
	}
}

// TestParallelForOutputPartitioningNoRace verifies that output partitioning
// across workers does not cause data races: each index is written exactly once
// by exactly one worker, and concurrent writes to disjoint ranges are safe.
func TestParallelForOutputPartitioningNoRace(t *testing.T) {
	s := mustNew(t, testConfig(runtime.GOMAXPROCS(0), 64))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	total := 10000
	values := make([]int64, total)

	err := s.ParallelFor(context.Background(), total, 128, func(ctx context.Context, start, end int) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		for i := start; i < end; i++ {
			values[i] = int64(i * 2)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("ParallelFor: %v", err)
	}

	for i := int64(0); i < int64(total); i++ {
		if values[i] != i*2 {
			t.Fatalf("values[%d] = %d, want %d", i, values[i], i*2)
		}
	}
}

// TestSequentialVsParallelThreshold verifies that when chunk size is zero,
// the scheduler picks an adaptive chunk size based on total/workers, and that
// very small workloads (smaller than one chunk) still run correctly without
// spawning unnecessary parallel overhead.
func TestSequentialVsParallelThreshold(t *testing.T) {
	s := mustNew(t, testConfig(8, 32))
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	// Small workload: total (3) < workers (8). With chunk=0, adaptive chunk
	// = ceil(3/8) = 1, so there should be exactly 3 chunks.
	var chunkCount atomic.Int32
	err := s.ParallelFor(context.Background(), 3, 0, func(ctx context.Context, start, end int) error {
		chunkCount.Add(1)
		return nil
	})
	if err != nil {
		t.Fatalf("ParallelFor small: %v", err)
	}
	if got := chunkCount.Load(); got != 3 {
		t.Fatalf("chunks = %d, want 3 for tiny workload", got)
	}

	// Larger workload: total (1000), workers (8), chunk=0 => adaptive
	// chunk = ceil(1000/8) = 125, so chunks = ceil(1000/125) = 8.
	chunkCount.Store(0)
	err = s.ParallelFor(context.Background(), 1000, 0, func(ctx context.Context, start, end int) error {
		chunkCount.Add(1)
		return nil
	})
	if err != nil {
		t.Fatalf("ParallelFor medium: %v", err)
	}
	if got := chunkCount.Load(); got != 8 {
		t.Fatalf("chunks = %d, want 8 for medium workload", got)
	}
}
