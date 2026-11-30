//go:build stress

package scheduler

import (
	"context"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"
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

func waitForBaseline(t *testing.T, baseline int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		runtime.GC()
		if current := runtime.NumGoroutine(); current <= baseline+2 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutines did not return: baseline=%d current=%d", baseline, runtime.NumGoroutine())
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestStressSchedulerCloseChurn(t *testing.T) {
	iterations := stressIterations(t)
	cycles := iterations / 10
	if cycles < 1 {
		cycles = 1
	}
	ctx := context.Background()

	for cycle := 0; cycle < cycles; cycle++ {
		baseline := runtime.NumGoroutine()
		s, err := New(Config{Workers: 4, Queue: 32, ChunkSize: 8, BLASThreads: 1})
		if err != nil {
			t.Fatalf("New at cycle %d: %v", cycle, err)
		}
		const tasks = 64
		for index := 0; index < tasks; index++ {
			if err := s.SubmitWait(ctx, func(context.Context) error {
				runtime.Gosched()
				return nil
			}); err != nil {
				t.Fatalf("SubmitWait at cycle %d task %d: %v", cycle, index, err)
			}
		}
		if err := s.Close(ctx); err != nil {
			t.Fatalf("Close at cycle %d: %v", cycle, err)
		}

		stats := s.Stats()
		if !stats.Closed || stats.Queued != 0 || stats.Running != 0 {
			t.Fatalf("scheduler state at cycle %d: %+v", cycle, stats)
		}
		if stats.Submitted != tasks || stats.Completed != tasks || stats.Failed != 0 || stats.Panics != 0 {
			t.Fatalf("task accounting at cycle %d: %+v", cycle, stats)
		}
		waitForBaseline(t, baseline)
	}
}
