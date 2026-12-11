package distributed

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// SaveWithManifest menulis checkpoint dan manifest yang saling konsisten.
func (m *CheckpointManager) SaveWithManifest(req CheckpointWriteRequest) error {
	if m == nil {
		return fmt.Errorf("%w: nil checkpoint manager", errs.ErrInvalidArgument)
	}
	if err := req.Sharding.Validate(m.worldSize); err != nil {
		return err
	}
	if err := req.RecoveryLimits.Validate(); err != nil {
		return err
	}
	elementType := req.DType
	if elementType == dtype.Invalid {
		elementType = dtype.Float32
	}
	if elementType != dtype.Float32 && elementType != dtype.Float64 {
		return fmt.Errorf("%w: checkpoint dtype %s", errs.ErrUnsupportedDType, elementType)
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if err := os.MkdirAll(m.dir, 0o755); err != nil {
		return fmt.Errorf("create checkpoint dir: %w", err)
	}
	checkpoint := &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           req.RunID,
		Epoch:           req.Epoch,
		WorldSize:       m.worldSize,
		Rank:            m.rank,
		Batch:           req.Batch,
		Timestamp:       time.Now(),
		DType:           elementType,
		ModelParams:     req.ModelParams,
		OptimizerParams: req.OptimizerParams,
		Metadata:        req.Metadata,
	}
	manifest, err := NewCheckpointManifest(checkpoint, req.Sharding, req.MembershipEpoch, req.RecoveryLimits)
	if err != nil {
		return err
	}
	shard := manifest.Shards[m.rank]
	if int64(len(req.ModelParams)) != shard.ParameterElements ||
		int64(len(req.OptimizerParams)) != shard.OptimizerElements {
		return fmt.Errorf("%w: local state length does not match manifest shard %d", errs.ErrInvalidArgument, m.rank)
	}

	checkpointPath := filepath.Join(m.dir, fmt.Sprintf("checkpoint_rank%d_batch%d.bin", m.rank, req.Batch))
	if err := checkpoint.Save(checkpointPath); err != nil {
		return err
	}
	return manifest.Save(ManifestPath(checkpointPath))
}

// LoadForResume memuat checkpoint dan manifest, lalu memvalidasi kecocokannya.
func (m *CheckpointManager) LoadForResume(batch int64, resume ResumeContext) (*DistributedCheckpoint, *CheckpointManifest, error) {
	if m == nil {
		return nil, nil, fmt.Errorf("%w: nil checkpoint manager", errs.ErrInvalidArgument)
	}
	checkpoint, err := m.Load(batch)
	if err != nil {
		return nil, nil, err
	}
	checkpointPath := filepath.Join(m.dir, fmt.Sprintf("checkpoint_rank%d_batch%d.bin", m.rank, batch))
	manifest, err := LoadManifest(ManifestPath(checkpointPath))
	if err != nil {
		return nil, nil, err
	}
	if err := manifest.ValidateForResume(resume); err != nil {
		return nil, nil, err
	}
	if (checkpoint.Version != legacyDistributedCheckpointVersion && checkpoint.Version != DefaultDistributedCheckpointVersion) ||
		string(checkpoint.RunID) != manifest.RunID ||
		checkpoint.Epoch != manifest.Epoch ||
		checkpoint.Batch != manifest.Batch ||
		checkpoint.WorldSize != manifest.WorldSize ||
		checkpoint.Rank != manifest.Rank ||
		resume.Identity.Rank != checkpoint.Rank {
		return nil, nil, fmt.Errorf("%w: checkpoint and manifest identity mismatch", errs.ErrInvalidState)
	}
	shard := manifest.Shards[checkpoint.Rank]
	if int64(len(checkpoint.ModelParams)) != shard.ParameterElements ||
		int64(len(checkpoint.OptimizerParams)) != shard.OptimizerElements {
		return nil, nil, fmt.Errorf("%w: checkpoint state length does not match manifest", errs.ErrInvalidState)
	}
	return checkpoint, manifest, nil
}
