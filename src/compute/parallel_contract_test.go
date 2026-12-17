package compute

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"testing"
)

// TestParallelForCancellationContract memastikan kontrak pembatalan:
// ctx yang sudah batal dikembalikan sebagai error konteks dan fn tidak
// pernah dijalankan.
func TestParallelForCancellationContract(t *testing.T) {
	backend := NewReferenceCPUBackendWithWorkers(4)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := backend.parallelFor(ctx, 8, func(_, _ int64) error {
		t.Error("fn must not run on an already-cancelled context")
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("parallelFor error = %v, want context.Canceled", err)
	}
}

// TestParallelForPanicContract menetapkan kontrak panic:
//   - workers==1 berjalan inline: panic merambat dan dapat dipulihkan pemanggil.
//   - workers>1: panic terjadi di goroutine worker dan menghentikan proses;
//     dibuktikan dengan subprocess yang harus berhenti tidak normal.
func TestParallelForPanicContract(t *testing.T) {
	if os.Getenv("GOTORCH_PANIC_CHILD") == "1" {
		backend := NewReferenceCPUBackendWithWorkers(4)
		_ = backend.parallelFor(context.Background(), 8, func(_, _ int64) error {
			panic("kernel-bug")
		})
		return // tidak tercapai bila kontrak benar
	}

	t.Run("workers=1 inline panic propagates", func(t *testing.T) {
		backend := NewReferenceCPUBackend()
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("expected panic to propagate from inline execution")
			}
		}()
		_ = backend.parallelFor(context.Background(), 1, func(_, _ int64) error {
			panic("inline-bug")
		})
	})

	t.Run("workers>1 worker panic terminates process", func(t *testing.T) {
		cmd := exec.Command(os.Args[0], "-test.run=TestParallelForPanicContract")
		cmd.Env = append(os.Environ(), "GOTORCH_PANIC_CHILD=1")
		if err := cmd.Run(); err == nil {
			t.Fatal("child process survived a panic in a worker goroutine; contract is process termination")
		}
	})
}
