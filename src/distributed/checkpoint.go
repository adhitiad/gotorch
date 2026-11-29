// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// DistributedCheckpoint adalah snapshot distributed training state.
type DistributedCheckpoint struct {
	// Version adalah format versi checkpoint.
	Version uint32
	// RunID adalah ID distributed run.
	RunID RunID
	// Epoch adalah world epoch saat checkpoint dibuat.
	Epoch uint64
	// WorldSize adalah jumlah worker dalam world.
	WorldSize uint32
	// Rank adalah rank worker yang membuat checkpoint.
	Rank uint32
	// Batch adalah nomor batch saat checkpoint dibuat.
	Batch int64
	// Timestamp adalah waktu checkpoint dibuat.
	Timestamp time.Time
	// ModelParams adalah parameter model yang disimpan.
	ModelParams []float32
	// OptimizerParams adalah parameter optimizer yang disimpan.
	OptimizerParams []float32
	// Metadata adalah metadata tambahan.
	Metadata map[string]string
}

// DefaultDistributedCheckpointVersion adalah versi format saat ini.
const DefaultDistributedCheckpointVersion uint32 = 1

// MarshalBinary menyandikan checkpoint menjadi format biner.
func (c *DistributedCheckpoint) MarshalBinary() ([]byte, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}

	var buf []byte
	buf = append(buf, make([]byte, 4+8+8+4+4+8+8)...)

	binary.LittleEndian.PutUint32(buf[0:4], c.Version)
	copy(buf[4:4+len(c.RunID)], []byte(c.RunID))
	binary.LittleEndian.PutUint64(buf[4+len(c.RunID):4+len(c.RunID)+8], c.Epoch)
	binary.LittleEndian.PutUint32(buf[4+len(c.RunID)+8:4+len(c.RunID)+8+4], c.WorldSize)
	binary.LittleEndian.PutUint32(buf[4+len(c.RunID)+8+4:4+len(c.RunID)+8+4+4], c.Rank)
	binary.LittleEndian.PutUint64(buf[4+len(c.RunID)+8+4+4:4+len(c.RunID)+8+4+4+8], uint64(c.Batch))
	binary.LittleEndian.PutUint64(buf[4+len(c.RunID)+8+4+4+8:4+len(c.RunID)+8+4+4+8+8], uint64(c.Timestamp.UnixNano()))

	offset := 4 + len(c.RunID) + 8 + 4 + 4 + 8 + 8

	// Model params
	binary.LittleEndian.PutUint32(buf[offset:offset+4], uint32(int32(len(c.ModelParams))))
	offset += 4
	for _, p := range c.ModelParams {
		buf = append(buf, make([]byte, 4)...)
		binary.LittleEndian.PutUint32(buf[offset:offset+4], float32ToBits(p))
		offset += 4
	}

	// Optimizer params
	binary.LittleEndian.PutUint32(buf[offset:offset+4], uint32(int32(len(c.OptimizerParams))))
	offset += 4
	for _, p := range c.OptimizerParams {
		buf = append(buf, make([]byte, 4)...)
		binary.LittleEndian.PutUint32(buf[offset:offset+4], float32ToBits(p))
		offset += 4
	}

	// Metadata
	binary.LittleEndian.PutUint32(buf[offset:offset+4], uint32(int32(len(c.Metadata))))
	offset += 4
	for k, v := range c.Metadata {
		binary.LittleEndian.PutUint32(buf[offset:offset+4], uint32(len(k)))
		offset += 4
		buf = append(buf, k...)
		offset += len(k)
		binary.LittleEndian.PutUint32(buf[offset:offset+4], uint32(len(v)))
		offset += 4
		buf = append(buf, v...)
		offset += len(v)
	}

	return buf, nil
}

// UnmarshalBinary mendekode checkpoint dari format biner.
func (c *DistributedCheckpoint) UnmarshalBinary(data []byte) error {
	if c == nil {
		return fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}
	if len(data) < 4+8+8+4+4+8+8 {
		return fmt.Errorf("%w: checkpoint data too short", errs.ErrInvalidSerialization)
	}

	offset := 0
	c.Version = binary.LittleEndian.Uint32(data[offset:])
	offset += 4

	// RunID is null-terminated string
	runIDLen := 0
	for offset+runIDLen < len(data) && data[offset+runIDLen] != 0 {
		runIDLen++
	}
	if offset+runIDLen >= len(data) {
		return fmt.Errorf("%w: truncated run ID", errs.ErrInvalidSerialization)
	}
	c.RunID = RunID(data[offset : offset+runIDLen])
	offset += runIDLen + 1

	c.Epoch = binary.LittleEndian.Uint64(data[offset:])
	offset += 8
	c.WorldSize = binary.LittleEndian.Uint32(data[offset:])
	offset += 4
	c.Rank = binary.LittleEndian.Uint32(data[offset:])
	offset += 4
	c.Batch = int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	c.Timestamp = time.Unix(0, int64(binary.LittleEndian.Uint64(data[offset:])))
	offset += 8

	// Model params
	modelParamsLen := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if offset+modelParamsLen*4 > len(data) {
		return fmt.Errorf("%w: truncated model params", errs.ErrInvalidSerialization)
	}
	c.ModelParams = make([]float32, modelParamsLen)
	for i := 0; i < modelParamsLen; i++ {
		bits := binary.LittleEndian.Uint32(data[offset:])
		offset += 4
		c.ModelParams[i] = bitsToFloat32(bits)
	}

	// Optimizer params
	optParamsLen := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if offset+optParamsLen*4 > len(data) {
		return fmt.Errorf("%w: truncated optimizer params", errs.ErrInvalidSerialization)
	}
	c.OptimizerParams = make([]float32, optParamsLen)
	for i := 0; i < optParamsLen; i++ {
		bits := binary.LittleEndian.Uint32(data[offset:])
		offset += 4
		c.OptimizerParams[i] = bitsToFloat32(bits)
	}

	// Metadata
	metaLen := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	c.Metadata = make(map[string]string, metaLen)
	for i := 0; i < metaLen; i++ {
		keyLen := int(binary.LittleEndian.Uint32(data[offset:]))
		offset += 4
		if offset+keyLen > len(data) {
			return fmt.Errorf("%w: truncated metadata key", errs.ErrInvalidSerialization)
		}
		key := string(data[offset : offset+keyLen])
		offset += keyLen

		valLen := int(binary.LittleEndian.Uint32(data[offset:]))
		offset += 4
		if offset+valLen > len(data) {
			return fmt.Errorf("%w: truncated metadata value", errs.ErrInvalidSerialization)
		}
		val := string(data[offset : offset+valLen])
		offset += valLen

		c.Metadata[key] = val
	}

	return nil
}

// Save menyimpan checkpoint ke file secara atomic.
func (c *DistributedCheckpoint) Save(path string) error {
	if c == nil {
		return fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}

	data, err := c.MarshalBinary()
	if err != nil {
		return err
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create checkpoint dir: %w", err)
	}

	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0o644); err != nil {
		return fmt.Errorf("write checkpoint tmp: %w", err)
	}

	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("rename checkpoint: %w", err)
	}

	return nil
}

// Load mendekode checkpoint dari file.
func Load(path string) (*DistributedCheckpoint, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read checkpoint: %w", err)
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
