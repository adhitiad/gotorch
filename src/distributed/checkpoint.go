// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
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
	// DType adalah dtype model yang disimpan.
	DType dtype.DType
	// ModelParams adalah parameter model yang disimpan.
	ModelParams []float32
	// OptimizerParams adalah parameter optimizer yang disimpan.
	OptimizerParams []float32
	// Metadata adalah metadata tambahan.
	Metadata map[string]string
}

// DefaultDistributedCheckpointVersion adalah versi format saat ini.
const DefaultDistributedCheckpointVersion uint32 = 1

// maxDistributedCheckpointFileBytes membatasi ukuran file checkpoint yang dibaca.
const maxDistributedCheckpointFileBytes int64 = 256 << 20

// MarshalBinary menyandikan checkpoint menjadi format biner.
func (c *DistributedCheckpoint) MarshalBinary() ([]byte, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}

	modelCount, err := checkedCheckpointCount(len(c.ModelParams))
	if err != nil {
		return nil, err
	}
	optimizerCount, err := checkedCheckpointCount(len(c.OptimizerParams))
	if err != nil {
		return nil, err
	}
	metadataCount, err := checkedCheckpointCount(len(c.Metadata))
	if err != nil {
		return nil, err
	}

	buf := make([]byte, 0, 64+(len(c.ModelParams)+len(c.OptimizerParams))*4)
	buf = appendCheckpointU32(buf, c.Version)
	buf = append(buf, []byte(c.RunID)...)
	buf = append(buf, 0)
	buf = appendCheckpointU64(buf, c.Epoch)
	buf = appendCheckpointU32(buf, c.WorldSize)
	buf = appendCheckpointU32(buf, c.Rank)
	buf = appendCheckpointU64(buf, uint64(c.Batch))
	buf = appendCheckpointU64(buf, uint64(c.Timestamp.UnixNano()))
	buf = appendCheckpointU32(buf, uint32(c.DType))
	buf = appendCheckpointU32(buf, modelCount)
	for _, p := range c.ModelParams {
		buf = appendCheckpointU32(buf, float32ToBits(p))
	}
	buf = appendCheckpointU32(buf, optimizerCount)
	for _, p := range c.OptimizerParams {
		buf = appendCheckpointU32(buf, float32ToBits(p))
	}
	buf = appendCheckpointU32(buf, metadataCount)
	keys := make([]string, 0, len(c.Metadata))
	for k := range c.Metadata {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := c.Metadata[k]
		keyLen, err := checkedCheckpointCount(len(k))
		if err != nil {
			return nil, err
		}
		valueLen, err := checkedCheckpointCount(len(v))
		if err != nil {
			return nil, err
		}
		buf = appendCheckpointU32(buf, keyLen)
		buf = append(buf, k...)
		buf = appendCheckpointU32(buf, valueLen)
		buf = append(buf, v...)
	}
	return buf, nil
}

// UnmarshalBinary mendekode checkpoint dari format biner.
func (c *DistributedCheckpoint) UnmarshalBinary(data []byte) error {
	if c == nil {
		return fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}

	offset := 0
	version, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	if version != DefaultDistributedCheckpointVersion {
		return fmt.Errorf("%w: distributed checkpoint version %d, supported %d",
			errs.ErrUnsupportedSerializationVersion, version, DefaultDistributedCheckpointVersion)
	}
	c.Version = version

	runIDLen := 0
	for offset+runIDLen < len(data) && data[offset+runIDLen] != 0 {
		runIDLen++
	}
	if offset+runIDLen >= len(data) {
		return fmt.Errorf("%w: truncated run ID", errs.ErrInvalidSerialization)
	}
	c.RunID = RunID(data[offset : offset+runIDLen])
	offset += runIDLen + 1

	c.Epoch, offset, err = readCheckpointU64(data, offset)
	if err != nil {
		return err
	}
	c.WorldSize, offset, err = readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	c.Rank, offset, err = readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	batch, offset, err := readCheckpointU64(data, offset)
	if err != nil {
		return err
	}
	c.Batch = int64(batch)
	timestamp, offset, err := readCheckpointU64(data, offset)
	if err != nil {
		return err
	}
	c.Timestamp = time.Unix(0, int64(timestamp))
	dtypeVal, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	c.DType = dtype.DType(dtypeVal)

	if c.WorldSize == 0 || c.Rank >= c.WorldSize {
		return fmt.Errorf("%w: distributed checkpoint world size/rank tidak konsisten: world=%d rank=%d",
			errs.ErrInvalidState, c.WorldSize, c.Rank)
	}

	modelCount, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	c.ModelParams, offset, err = readCheckpointFloats(data, offset, modelCount)
	if err != nil {
		return fmt.Errorf("model params: %w", err)
	}

	optimizerCount, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	c.OptimizerParams, offset, err = readCheckpointFloats(data, offset, optimizerCount)
	if err != nil {
		return fmt.Errorf("optimizer params: %w", err)
	}

	metaCount, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	c.Metadata = make(map[string]string, metaCount)
	for i := uint32(0); i < metaCount; i++ {
		keyLen, next, err := readCheckpointU32(data, offset)
		if err != nil {
			return fmt.Errorf("metadata key length: %w", err)
		}
		offset = next
		key, next, err := readCheckpointBytes(data, offset, keyLen)
		if err != nil {
			return fmt.Errorf("metadata key: %w", err)
		}
		offset = next

		valueLen, next, err := readCheckpointU32(data, offset)
		if err != nil {
			return fmt.Errorf("metadata value length: %w", err)
		}
		offset = next
		value, next, err := readCheckpointBytes(data, offset, valueLen)
		if err != nil {
			return fmt.Errorf("metadata value: %w", err)
		}
		offset = next
		c.Metadata[string(key)] = string(value)
	}
	return nil
}

func checkedCheckpointCount(length int) (uint32, error) {
	if int64(length) > int64(^uint32(0)) {
		return 0, fmt.Errorf("%w: checkpoint element count overflows uint32", errs.ErrInvalidArgument)
	}
	return uint32(length), nil
}

func appendCheckpointU32(dst []byte, value uint32) []byte {
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], value)
	return append(dst, buf[:]...)
}

func appendCheckpointU64(dst []byte, value uint64) []byte {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], value)
	return append(dst, buf[:]...)
}

func readCheckpointU32(data []byte, offset int) (uint32, int, error) {
	if offset < 0 || offset+4 > len(data) {
		return 0, offset, fmt.Errorf("%w: truncated uint32", errs.ErrInvalidSerialization)
	}
	return binary.LittleEndian.Uint32(data[offset:]), offset + 4, nil
}

func readCheckpointU64(data []byte, offset int) (uint64, int, error) {
	if offset < 0 || offset+8 > len(data) {
		return 0, offset, fmt.Errorf("%w: truncated uint64", errs.ErrInvalidSerialization)
	}
	return binary.LittleEndian.Uint64(data[offset:]), offset + 8, nil
}

func readCheckpointBytes(data []byte, offset int, length uint32) ([]byte, int, error) {
	if int64(length) > int64(len(data)-offset) {
		return nil, offset, fmt.Errorf("%w: truncated byte field", errs.ErrInvalidSerialization)
	}
	return data[offset : offset+int(length)], offset + int(length), nil
}

func readCheckpointFloats(data []byte, offset int, count uint32) ([]float32, int, error) {
	if int64(count) > int64(len(data)-offset)/4 {
		return nil, offset, fmt.Errorf("%w: truncated float32 field", errs.ErrInvalidSerialization)
	}
	values := make([]float32, count)
	for i := range values {
		bits, next, err := readCheckpointU32(data, offset)
		if err != nil {
			return nil, offset, err
		}
		offset = next
		values[i] = bitsToFloat32(bits)
	}
	return values, offset, nil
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
