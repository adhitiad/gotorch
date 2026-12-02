package distributed

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestRecoverFromDeadWorker verifikasi bahwa recoverFromDeadWorker dapat
// menemukan checkpoint dari worker yang mati.
func TestRecoverFromDeadWorker(t *testing.T) {
	tmpDir := t.TempDir()

	m := NewCheckpointManager(tmpDir, 0, 3)

	// Simpan checkpoint untuk worker 1 (yang mati)
	cp := &DistributedCheckpoint{
		Version:     DefaultDistributedCheckpointVersion,
		RunID:       "run-1",
		Epoch:       1,
		WorldSize:   3,
		Rank:        1,
		Batch:       200,
		Timestamp:   time.Now(),
		DType:       dtype.Float64,
		ModelParams: []float32{1.0, 2.0},
		Metadata: map[string]string{
			"model": "mlp",
		},
	}

	if err := cp.Save(filepath.Join(m.dir, "checkpoint_rank1_batch200.bin")); err != nil {
		t.Fatalf("Simpan checkpoint: %v", err)
	}

	// Coba recover worker 1 (yang mati)
	cpRecovered, err := m.RecoverFromDeadWorker(WorkerID("w1"))
	if err != nil {
		t.Fatalf("RecoverFromDeadWorker: %v", err)
	}
	if cpRecovered == nil {
		t.Fatal("harus dapat recovered checkpoint untuk worker yang mati")
	}
	if cpRecovered.Rank != 1 {
		t.Fatalf("recovered rank = %d, want 1", cpRecovered.Rank)
	}
	if cpRecovered.Batch != 200 {
		t.Fatalf("recovered batch = %d, want 200", cpRecovered.Batch)
	}

	// Coba recover worker 0 (yang masih hidup, tidak mati)
	cp0, err := m.RecoverFromDeadWorker(WorkerID("w0"))
	if err != nil {
		t.Fatalf("RecoverFromDeadWorker: %v", err)
	}
	if cp0 != nil {
		t.Fatal("recover dari worker yang masih hidup harus mengembalikan nil")
	}
}

// TestRecoverFromDeadWorkerWithValidation verifikasi bahwa
// RecoverFromDeadWorkerWithValidation dapat memvalidasi checkpoint
// setelah recover dari worker yang mati.
func TestRecoverFromDeadWorkerWithValidation(t *testing.T) {
	tmpDir := t.TempDir()

	m := NewCheckpointManager(tmpDir, 0, 3)

	// Simpan checkpoint untuk worker 1 (yang mati)
	cp := &DistributedCheckpoint{
		Version:     DefaultDistributedCheckpointVersion,
		RunID:       "run-1",
		Epoch:       1,
		WorldSize:   3,
		Rank:        1,
		Batch:       200,
		Timestamp:   time.Now(),
		DType:       dtype.Float32,
		ModelParams: []float32{1.0, 2.0},
		Metadata: map[string]string{
			"model": "mlp",
		},
	}

	if err := cp.Save(filepath.Join(m.dir, "checkpoint_rank1_batch200.bin")); err != nil {
		t.Fatalf("Simpan checkpoint: %v", err)
	}

	// Recover dengan validasi dtype float32 (harus berhasil)
	recovered, err := m.RecoverFromDeadWorkerWithValidation(WorkerID("w1"), dtype.Float32)
	if err != nil {
		t.Fatalf("RecoverFromDeadWorkerWithValidation: %v", err)
	}
	if recovered == nil {
		t.Fatal("diperoleh recovered checkpoint")
	}
	if recovered.DType != dtype.Float32 {
		t.Fatalf("recovered dtype = %v, want Float32", recovered.DType)
	}

	// Coba recover dengan dtype float64 (harus gagal)
	_, err = m.RecoverFromDeadWorkerWithValidation(WorkerID("w1"), dtype.Float64)
	if err == nil {
		t.Fatal("harus mengembalikan error ketika dtype tidak cocok")
	}

	// Coba recover worker yang tidak ada
	_, err = m.RecoverFromDeadWorkerWithValidation(WorkerID("w99"), dtype.Float32)
	if err == nil {
		t.Fatal("harus mengembalikan error untuk worker yang tidak ada")
	}
}

// TestRecoverFromDeadWorkerNoCheckpoint verifikasi bahwa
// RecoverFromDeadWorker mengembalikan nil jika tidak ada checkpoint.
func TestRecoverFromDeadWorkerNoCheckpoint(t *testing.T) {
	m := NewCheckpointManager(t.TempDir(), 0, 3)

	cp, err := m.RecoverFromDeadWorker(WorkerID("w1"))
	if err != nil {
		t.Fatalf("RecoverFromDeadWorker: %v", err)
	}
	if cp != nil {
		t.Fatal("harus mengembalikan nil jika tidak ada checkpoint")
	}
}

var _ = errs.ErrInvalidArgument
