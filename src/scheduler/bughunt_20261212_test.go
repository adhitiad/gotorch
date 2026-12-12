package scheduler

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi bug-hunt 2026-12-12 (B11): task yang memanggil
// Close(context.Background()) sebelumnya lolos penjaga workerKey
// (ctx Background tidak membawa penanda) lalu deadlock permanen:
// shutdown menunggu worker yang menunggu Close itu sendiri.
func TestSchedulerCloseFromTaskWithBackgroundContextRejected(t *testing.T) {
	s, err := New(Config{Workers: 1, Queue: 4})
	if err != nil {
		t.Fatal(err)
	}
	taskErr := make(chan error, 1)
	future, err := s.Submit(context.Background(), func(ctx context.Context) error {
		err := s.Close(context.Background())
		taskErr <- err
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-taskErr:
		if !errors.Is(err, errs.ErrInvalidState) {
			t.Fatalf("Close from task err = %v, want ErrInvalidState", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Close(context.Background()) from task deadlocked (no return within 2s)")
	}
	waitCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := future.Wait(waitCtx); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("future err = %v, want ErrInvalidState", err)
	}
	// Scheduler tetap dapat ditutup secara normal dari luar worker.
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer closeCancel()
	if err := s.Close(closeCtx); err != nil {
		t.Fatalf("Close from outside after rejected in-task Close: %v", err)
	}
}
