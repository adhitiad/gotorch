package distributed

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// CheckpointManifestVersion adalah versi format manifest saat ini.
const CheckpointManifestVersion uint32 = 1

const manifestMaxBytes int64 = 1 << 20

// CheckpointSharding mendeskripsikan state lengkap yang di-shard ke seluruh rank.
type CheckpointSharding struct {
	Strategy               ShardLayout
	TotalParameters        int64
	TotalOptimizerElements int64
}

// Validate memeriksa jumlah elemen dan layout sharding.
func (s CheckpointSharding) Validate(worldSize uint32) error {
	if err := s.Strategy.Validate(); err != nil {
		return err
	}
	if worldSize == 0 {
		return fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if s.TotalParameters < 0 || s.TotalOptimizerElements < 0 {
		return fmt.Errorf("%w: total elements must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// ShardManifest mendeskripsikan bagian state yang dimiliki satu rank.
type ShardManifest struct {
	Rank              uint32 `json:"rank"`
	Offset            int64  `json:"offset"`
	Length            int64  `json:"length"`
	Stride            int64  `json:"stride"`
	ParameterElements int64  `json:"parameter_elements"`
	OptimizerElements int64  `json:"optimizer_elements"`
}

// CheckpointManifest adalah manifest versioned yang menjadi gerbang resume.
type CheckpointManifest struct {
	Version                uint32              `json:"version"`
	RunID                  string              `json:"run_id"`
	Epoch                  uint64              `json:"epoch"`
	MembershipEpoch        uint64              `json:"membership_epoch"`
	Batch                  int64               `json:"batch"`
	WorldSize              uint32              `json:"world_size"`
	Rank                   uint32              `json:"rank"`
	ShardingStrategy       string              `json:"sharding_strategy"`
	TotalParameters        int64               `json:"total_parameters"`
	TotalOptimizerElements int64               `json:"total_optimizer_elements"`
	Shards                 []ShardManifest     `json:"shards"`
	Resumable              bool                `json:"resumable"`
	RecoveryLimits         ShardRecoveryLimits `json:"recovery_limits"`
	CreatedAt              time.Time           `json:"created_at"`
}

// NewCheckpointManifest membangun manifest dari checkpoint dan informasi sharding.
func NewCheckpointManifest(
	checkpoint *DistributedCheckpoint,
	sharding CheckpointSharding,
	membershipEpoch uint64,
	limits ShardRecoveryLimits,
) (*CheckpointManifest, error) {
	if checkpoint == nil {
		return nil, fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}
	if err := sharding.Validate(checkpoint.WorldSize); err != nil {
		return nil, err
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if limits.MaxGatheredElements < sharding.TotalParameters ||
		limits.MaxGatheredElements < sharding.TotalOptimizerElements {
		return nil, &ResourceLimitError{
			Limit:   "gathered_elements",
			Actual:  max64(sharding.TotalParameters, sharding.TotalOptimizerElements),
			Allowed: limits.MaxGatheredElements,
		}
	}

	paramRanges, err := ShardRanges(sharding.Strategy, checkpoint.WorldSize, sharding.TotalParameters)
	if err != nil {
		return nil, err
	}
	optimizerRanges, err := ShardRanges(sharding.Strategy, checkpoint.WorldSize, sharding.TotalOptimizerElements)
	if err != nil {
		return nil, err
	}

	shards := make([]ShardManifest, checkpoint.WorldSize)
	for rank := uint32(0); rank < checkpoint.WorldSize; rank++ {
		shards[rank] = ShardManifest{
			Rank:              rank,
			Offset:            paramRanges[rank].Offset,
			Length:            paramRanges[rank].Length,
			Stride:            paramRanges[rank].Stride,
			ParameterElements: paramRanges[rank].Length,
			OptimizerElements: optimizerRanges[rank].Length,
		}
	}

	manifest := &CheckpointManifest{
		Version:                CheckpointManifestVersion,
		RunID:                  string(checkpoint.RunID),
		Epoch:                  checkpoint.Epoch,
		MembershipEpoch:        membershipEpoch,
		Batch:                  checkpoint.Batch,
		WorldSize:              checkpoint.WorldSize,
		Rank:                   checkpoint.Rank,
		ShardingStrategy:       sharding.Strategy.String(),
		TotalParameters:        sharding.TotalParameters,
		TotalOptimizerElements: sharding.TotalOptimizerElements,
		Shards:                 shards,
		Resumable:              true,
		RecoveryLimits:         limits,
		CreatedAt:              checkpoint.Timestamp,
	}
	if err := manifest.Validate(); err != nil {
		return nil, err
	}
	return manifest, nil
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// Validate memeriksa konsistensi internal manifest tanpa bergantung pada file.
func (m *CheckpointManifest) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil checkpoint manifest", errs.ErrInvalidArgument)
	}
	if m.Version != CheckpointManifestVersion {
		return fmt.Errorf("%w: manifest version %d", errs.ErrUnsupportedSerializationVersion, m.Version)
	}
	if strings.TrimSpace(m.RunID) == "" {
		return fmt.Errorf("%w: run ID is required", errs.ErrInvalidArgument)
	}
	if m.WorldSize == 0 || m.Rank >= m.WorldSize {
		return fmt.Errorf("%w: rank %d must be less than world size %d", errs.ErrInvalidArgument, m.Rank, m.WorldSize)
	}
	layout, err := ParseShardLayout(m.ShardingStrategy)
	if err != nil {
		return err
	}
	sharding := CheckpointSharding{
		Strategy:               layout,
		TotalParameters:        m.TotalParameters,
		TotalOptimizerElements: m.TotalOptimizerElements,
	}
	if err := sharding.Validate(m.WorldSize); err != nil {
		return err
	}
	if err := m.RecoveryLimits.Validate(); err != nil {
		return err
	}
	if len(m.Shards) != int(m.WorldSize) {
		return fmt.Errorf("%w: got %d shard entries for world size %d", errs.ErrInvalidArgument, len(m.Shards), m.WorldSize)
	}

	paramRanges, err := ShardRanges(layout, m.WorldSize, m.TotalParameters)
	if err != nil {
		return err
	}
	optimizerRanges, err := ShardRanges(layout, m.WorldSize, m.TotalOptimizerElements)
	if err != nil {
		return err
	}
	for rank, shard := range m.Shards {
		if shard.Rank != uint32(rank) {
			return fmt.Errorf("%w: shard entries must be sorted by rank", errs.ErrInvalidArgument)
		}
		want := paramRanges[rank]
		if shard.Offset != want.Offset || shard.Length != want.Length || shard.Stride != want.Stride ||
			shard.ParameterElements != want.Length || shard.OptimizerElements != optimizerRanges[rank].Length {
			return fmt.Errorf("%w: shard entry %d does not match declared sharding", errs.ErrInvalidArgument, rank)
		}
	}
	return nil
}

// ResumeContext adalah identitas dan batas state saat resume dilakukan.
type ResumeContext struct {
	Identity         Identity
	ExpectedStrategy ShardLayout
}

// ValidateForResume memeriksa apakah manifest dapat dipakai oleh identitas saat ini.
func (m *CheckpointManifest) ValidateForResume(resume ResumeContext) error {
	if m == nil {
		return fmt.Errorf("%w: nil checkpoint manifest", errs.ErrInvalidArgument)
	}
	if err := m.Validate(); err != nil {
		return err
	}
	if err := resume.Identity.Validate(); err != nil {
		return err
	}
	if !m.Resumable {
		return fmt.Errorf("%w: checkpoint manifest is marked non-resumable", errs.ErrInvalidState)
	}
	if resume.Identity.RunID != m.RunID {
		return fmt.Errorf("%w: run ID %q does not match manifest run %q", errs.ErrInvalidDistributedID, resume.Identity.RunID, m.RunID)
	}
	if resume.Identity.WorldSize != m.WorldSize {
		return fmt.Errorf("%w: resume world size %d does not match manifest world size %d", errs.ErrInvalidDistributedID, resume.Identity.WorldSize, m.WorldSize)
	}
	if resume.Identity.Epoch != m.MembershipEpoch {
		return fmt.Errorf("%w: membership epoch %d does not match manifest epoch %d", errs.ErrInvalidDistributedID, resume.Identity.Epoch, m.MembershipEpoch)
	}
	if resume.Identity.Rank >= m.WorldSize {
		return fmt.Errorf("%w: resume rank %d must be less than world size %d", errs.ErrInvalidDistributedID, resume.Identity.Rank, m.WorldSize)
	}
	if resume.Identity.Rank != m.Rank {
		return fmt.Errorf("%w: resume rank %d does not match manifest rank %d", errs.ErrInvalidDistributedID, resume.Identity.Rank, m.Rank)
	}
	if resume.ExpectedStrategy != 0 {
		layout, err := ParseShardLayout(m.ShardingStrategy)
		if err != nil {
			return err
		}
		if layout != resume.ExpectedStrategy {
			return fmt.Errorf("%w: resume layout %s does not match manifest layout %s", errs.ErrInvalidState, resume.ExpectedStrategy, layout)
		}
	}
	return nil
}

// Save menulis manifest secara atomik ke path yang diberikan.
func (m *CheckpointManifest) Save(path string) error {
	if err := m.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal checkpoint manifest: %w", err)
	}
	if int64(len(data)) > manifestMaxBytes {
		return &ResourceLimitError{Limit: "manifest_bytes", Actual: int64(len(data)), Allowed: manifestMaxBytes}
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create manifest dir: %w", err)
	}
	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0o644); err != nil {
		return fmt.Errorf("write manifest tmp: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("rename manifest: %w", err)
	}
	return nil
}

// ParseManifest mengurai dan memvalidasi manifest dengan batas ukuran tetap.
func ParseManifest(data []byte) (*CheckpointManifest, error) {
	if int64(len(data)) > manifestMaxBytes {
		return nil, fmt.Errorf("%w: checkpoint manifest exceeds %d bytes", errs.ErrInvalidSerialization, manifestMaxBytes)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	manifest := &CheckpointManifest{}
	if err := decoder.Decode(manifest); err != nil {
		return nil, fmt.Errorf("%w: decode checkpoint manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("%w: checkpoint manifest has trailing data", errs.ErrInvalidSerialization)
		}
		return nil, fmt.Errorf("%w: decode checkpoint manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := manifest.Validate(); err != nil {
		return nil, err
	}
	return manifest, nil
}

// LoadManifest membaca dan memvalidasi manifest dengan batas ukuran tetap.
func LoadManifest(path string) (*CheckpointManifest, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open checkpoint manifest: %w", err)
	}
	defer file.Close()

	data, err := io.ReadAll(io.LimitReader(file, manifestMaxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read checkpoint manifest: %w", err)
	}
	if int64(len(data)) > manifestMaxBytes {
		return nil, fmt.Errorf("%w: checkpoint manifest exceeds %d bytes", errs.ErrInvalidSerialization, manifestMaxBytes)
	}
	return ParseManifest(data)
}

// ManifestPath mengembalikan path manifest yang menyertai file checkpoint.
func ManifestPath(checkpointPath string) string {
	return strings.TrimSuffix(checkpointPath, ".bin") + ".manifest.json"
}

// CheckpointWriteRequest adalah input penulisan checkpoint beserta manifestnya.
type CheckpointWriteRequest struct {
	Batch           int64
	ModelParams     []float32
	OptimizerParams []float32
	RunID           RunID
	Epoch           uint64
	MembershipEpoch uint64
	Metadata        map[string]string
	DType           dtype.DType
	Sharding        CheckpointSharding
	RecoveryLimits  ShardRecoveryLimits
}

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
