// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sort"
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

// DefaultDistributedCheckpointVersion adalah versi format saat ini. Versi 2
// menambah trailer checksum SHA-256 atas seluruh payload; versi 1 dibaca
// sebagai legacy tanpa checksum.
const DefaultDistributedCheckpointVersion uint32 = 2

// legacyDistributedCheckpointVersion adalah versi format lama yang masih
// dapat dibaca (tanpa checksum).
const legacyDistributedCheckpointVersion uint32 = 1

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

	version := c.Version
	if version == 0 {
		version = DefaultDistributedCheckpointVersion
	}

	buf := make([]byte, 0, 64+(len(c.ModelParams)+len(c.OptimizerParams))*4)
	buf = appendCheckpointU32(buf, version)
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
	if version == DefaultDistributedCheckpointVersion {
		checksum := sha256.Sum256(buf)
		buf = append(buf, checksum[:]...)
	}
	return buf, nil
}

// UnmarshalBinary mendekode checkpoint dari format biner. Payload versi
// saat ini terverifikasi checksum SHA-256 sebelum field apa pun dipercaya.
// Receiver hanya berubah setelah seluruh payload lolos validasi (termasuk
// tidak adanya byte sisa), sehingga kegagalan dekode tidak meninggalkan
// receiver terisi sebagian. Versi legacy (1) dibaca tanpa checksum tetapi
// tetap ditolak bila terdapat byte sisa.
func (c *DistributedCheckpoint) UnmarshalBinary(data []byte) error {
	if c == nil {
		return fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}

	offset := 0
	version, offset, err := readCheckpointU32(data, offset)
	if err != nil {
		return err
	}
	if version != legacyDistributedCheckpointVersion && version != DefaultDistributedCheckpointVersion {
		return fmt.Errorf("%w: distributed checkpoint version %d, supported %d and %d",
			errs.ErrUnsupportedSerializationVersion, version, legacyDistributedCheckpointVersion, DefaultDistributedCheckpointVersion)
	}

	body := data
	if version == DefaultDistributedCheckpointVersion {
		if len(data) < sha256.Size {
			return fmt.Errorf("%w: distributed checkpoint truncated", errs.ErrInvalidSerialization)
		}
		payload := data[:len(data)-sha256.Size]
		trailer := data[len(data)-sha256.Size:]
		sum := sha256.Sum256(payload)
		if subtle.ConstantTimeCompare(sum[:], trailer) != 1 {
			return fmt.Errorf("%w: distributed checkpoint checksum mismatch", errs.ErrInvalidSerialization)
		}
		body = payload
	}

	runIDLen := 0
	for offset+runIDLen < len(body) && body[offset+runIDLen] != 0 {
		runIDLen++
	}
	if offset+runIDLen >= len(body) {
		return fmt.Errorf("%w: truncated run ID", errs.ErrInvalidSerialization)
	}
	runID := RunID(body[offset : offset+runIDLen])
	offset += runIDLen + 1

	epoch, offset, err := readCheckpointU64(body, offset)
	if err != nil {
		return err
	}
	worldSize, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}
	rank, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}
	batch, offset, err := readCheckpointU64(body, offset)
	if err != nil {
		return err
	}
	timestamp, offset, err := readCheckpointU64(body, offset)
	if err != nil {
		return err
	}
	dtypeVal, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}

	if worldSize == 0 || rank >= worldSize {
		return fmt.Errorf("%w: distributed checkpoint world size/rank tidak konsisten: world=%d rank=%d",
			errs.ErrInvalidState, worldSize, rank)
	}

	modelCount, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}
	modelParams, offset, err := readCheckpointFloats(body, offset, modelCount)
	if err != nil {
		return fmt.Errorf("model params: %w", err)
	}

	optimizerCount, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}
	optimizerParams, offset, err := readCheckpointFloats(body, offset, optimizerCount)
	if err != nil {
		return fmt.Errorf("optimizer params: %w", err)
	}

	metaCount, offset, err := readCheckpointU32(body, offset)
	if err != nil {
		return err
	}
	// Setiap entri minimal memuat dua panjang uint32; batasi alokasi
	// sebelum mempercayai header metadata.
	if uint64(metaCount) > uint64(len(body)-offset)/8 {
		return fmt.Errorf("%w: metadata count %d inconsistent with payload size", errs.ErrInvalidSerialization, metaCount)
	}
	metadata := make(map[string]string, metaCount)
	for i := uint32(0); i < metaCount; i++ {
		keyLen, next, err := readCheckpointU32(body, offset)
		if err != nil {
			return fmt.Errorf("metadata key length: %w", err)
		}
		offset = next
		key, next, err := readCheckpointBytes(body, offset, keyLen)
		if err != nil {
			return fmt.Errorf("metadata key: %w", err)
		}
		offset = next

		valueLen, next, err := readCheckpointU32(body, offset)
		if err != nil {
			return fmt.Errorf("metadata value length: %w", err)
		}
		offset = next
		value, next, err := readCheckpointBytes(body, offset, valueLen)
		if err != nil {
			return fmt.Errorf("metadata value: %w", err)
		}
		offset = next
		metadata[string(key)] = string(value)
	}

	if offset != len(body) {
		return fmt.Errorf("%w: distributed checkpoint has %d trailing bytes", errs.ErrInvalidSerialization, len(body)-offset)
	}

	c.Version = version
	c.RunID = runID
	c.Epoch = epoch
	c.WorldSize = worldSize
	c.Rank = rank
	c.Batch = int64(batch)
	c.Timestamp = time.Unix(0, int64(timestamp))
	c.DType = dtype.DType(dtypeVal)
	c.ModelParams = modelParams
	c.OptimizerParams = optimizerParams
	c.Metadata = metadata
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

	tmpFile, err := os.CreateTemp(dir, ".checkpoint-*.tmp")
	if err != nil {
		return fmt.Errorf("create checkpoint tmp: %w", err)
	}
	tmpPath := tmpFile.Name()
	cleanup := func() {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
	}
	if _, err := tmpFile.Write(data); err != nil {
		cleanup()
		return fmt.Errorf("write checkpoint tmp: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("sync checkpoint tmp: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		cleanup()
		return fmt.Errorf("close checkpoint tmp: %w", err)
	}

	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("rename checkpoint: %w", err)
	}

	return nil
}
