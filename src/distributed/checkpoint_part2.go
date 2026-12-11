package distributed

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Load mendekode checkpoint dari file.
func Load(path string) (*DistributedCheckpoint, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read checkpoint: %w", err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat checkpoint: %w", err)
	}
	if info.Size() > maxDistributedCheckpointFileBytes {
		return nil, fmt.Errorf("%w: distributed checkpoint exceeds %d bytes", errs.ErrInvalidArgument, maxDistributedCheckpointFileBytes)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxDistributedCheckpointFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read checkpoint: %w", err)
	}
	if int64(len(data)) > maxDistributedCheckpointFileBytes {
		return nil, fmt.Errorf("%w: distributed checkpoint exceeds %d bytes", errs.ErrInvalidArgument, maxDistributedCheckpointFileBytes)
	}

	c := &DistributedCheckpoint{}
	if err := c.UnmarshalBinary(data); err != nil {
		return nil, err
	}

	return c, nil
}

// CheckpointManager mengelola checkpoint distributed training.
type CheckpointManager struct {
	mu        sync.Mutex
	dir       string
	rank      uint32
	worldSize uint32
}

// NewCheckpointManager membuat manager checkpoint baru.
func NewCheckpointManager(dir string, rank uint32, worldSize uint32) *CheckpointManager {
	return &CheckpointManager{
		dir:       dir,
		rank:      rank,
		worldSize: worldSize,
	}
}

// Save menyimpan checkpoint distributed dengan nama file yang mencakup rank dan batch.
func (m *CheckpointManager) Save(batch int64, modelParams []float32, optimizerParams []float32, runID RunID, epoch uint64, metadata map[string]string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := os.MkdirAll(m.dir, 0o755); err != nil {
		return fmt.Errorf("create checkpoint dir: %w", err)
	}

	c := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           runID,
		Epoch:           epoch,
		WorldSize:       m.worldSize,
		Rank:            m.rank,
		Batch:           batch,
		Timestamp:       time.Now(),
		DType:           dtype.Float32,
		ModelParams:     modelParams,
		OptimizerParams: optimizerParams,
		Metadata:        metadata,
	}

	filename := fmt.Sprintf("checkpoint_rank%d_batch%d.bin", m.rank, batch)
	path := filepath.Join(m.dir, filename)

	return c.Save(path)
}

// Load memuat checkpoint untuk rank tertentu pada batch tertentu.
func (m *CheckpointManager) Load(batch int64) (*DistributedCheckpoint, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	filename := fmt.Sprintf("checkpoint_rank%d_batch%d.bin", m.rank, batch)
	path := filepath.Join(m.dir, filename)

	return Load(path)
}

// LatestBatch menemukan batch terbaru yang memiliki checkpoint.
func (m *CheckpointManager) LatestBatch() (int64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	entries, err := os.ReadDir(m.dir)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil
		}
		return 0, fmt.Errorf("read checkpoint dir: %w", err)
	}

	latest := int64(-1)
	for _, entry := range entries {
		if !entry.IsDir() {
			var batch int64
			var foundRank uint32
			if _, err := fmt.Sscanf(entry.Name(), "checkpoint_rank%d_batch%d.bin", &foundRank, &batch); err == nil {
				if foundRank == m.rank && batch > latest {
					latest = batch
				}
			}
		}
	}

	return latest, nil
}

// RecoverFromDeadWorker mencoba memulihkan checkpoint dari worker yang mati.
// WorkerID harus mengikuti konvensi "w<rank>"; gunakan RecoverForRank bila
// identitas worker tidak mengikuti konvensi tersebut.
func (m *CheckpointManager) RecoverFromDeadWorker(deadWorkerID WorkerID) (*DistributedCheckpoint, error) {
	var rank uint32
	if _, err := fmt.Sscanf(string(deadWorkerID), "w%d", &rank); err != nil {
		return nil, fmt.Errorf("%w: worker ID %q does not encode a rank", errs.ErrInvalidDistributedID, deadWorkerID)
	}
	return m.RecoverForRank(rank)
}

// RecoverForRank memulihkan checkpoint terbaru milik rank tertentu.
func (m *CheckpointManager) RecoverForRank(rank uint32) (*DistributedCheckpoint, error) {
	if m == nil {
		return nil, fmt.Errorf("%w: nil checkpoint manager", errs.ErrInvalidArgument)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.dir == "" {
		return nil, fmt.Errorf("%w: checkpoint directory not set", errs.ErrInvalidArgument)
	}
	if rank >= m.worldSize {
		return nil, fmt.Errorf("%w: rank %d must be less than world size %d", errs.ErrInvalidDistributedID, rank, m.worldSize)
	}

	entries, err := os.ReadDir(m.dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("read checkpoint dir: %w", err)
	}

	latest := int64(-1)
	latestPath := ""
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		var batch int64
		var foundRank uint32
		if _, err := fmt.Sscanf(entry.Name(), "checkpoint_rank%d_batch%d.bin", &foundRank, &batch); err != nil {
			continue
		}
		if foundRank != rank {
			continue
		}
		if batch > latest {
			latest = batch
			latestPath = filepath.Join(m.dir, entry.Name())
		}
	}
	if latest < 0 {
		return nil, nil
	}

	checkpoint, err := Load(latestPath)
	if err != nil {
		return nil, fmt.Errorf("load checkpoint for rank %d: %w", rank, err)
	}
	// Identitas isi checkpoint wajib cocok dengan yang diminta (nama file
	// saja tidak cukup: berkas bernama rank lain dapat berisi shard lain).
	if checkpoint.Rank != rank || checkpoint.Batch != latest || checkpoint.WorldSize != m.worldSize {
		return nil, fmt.Errorf("%w: checkpoint %q identity rank=%d batch=%d worldSize=%d does not match requested rank=%d batch=%d worldSize=%d",
			errs.ErrInvalidArgument, latestPath, checkpoint.Rank, checkpoint.Batch, checkpoint.WorldSize, rank, latest, m.worldSize)
	}
	return checkpoint, nil
}

// RecoverFromDeadWorkerWithValidation mirip RecoverFromDeadWorker tetapi juga
// memvalidasi bahwa checkpoint dapat digunakan untuk resume. Fungsi ini
// memeriksa bahwa checkpoint memiliki metadata yang valid dan dapat
// digunakan untuk melatih ulang dari titik terakhir yang tersimpan.
func (m *CheckpointManager) RecoverFromDeadWorkerWithValidation(deadWorkerID WorkerID, expectedDtype dtype.DType) (*DistributedCheckpoint, error) {
	cp, err := m.RecoverFromDeadWorker(deadWorkerID)
	if err != nil {
		return nil, err
	}
	if cp == nil {
		return nil, fmt.Errorf("%w: no checkpoint found for dead worker %s", errs.ErrInvalidArgument, deadWorkerID)
	}

	// Validasi dtype: cek tipe didukung
	if cp.DType != dtype.Float32 && cp.DType != dtype.Float64 {
		return nil, fmt.Errorf("%w: checkpoint dtype %v not supported", errs.ErrUnsupportedDType, cp.DType)
	}

	// Validasi dtype harus cocok dengan yang diharapkan
	if cp.DType != expectedDtype {
		return nil, fmt.Errorf("%w: checkpoint dtype %v, expected %v", errs.ErrInvalidArgument, cp.DType, expectedDtype)
	}

	return cp, nil
}
