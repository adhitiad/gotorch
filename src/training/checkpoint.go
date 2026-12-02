// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// dan checkpoint untuk P8 (Training & Inference Runtime).
package training

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// checkpointMagic adalah identifikasi file checkpoint GoTorch.
var checkpointMagic = [8]byte{'G', 'O', 'T', 'C', 'K', 'P', 'T', '0'}

// checkpointVersion adalah versi format checkpoint saat ini. Setiap perubahan
// yang tidak kompatibel mundur harus meningkatkan versi ini dan menambahkan
// logika migrasi di UnmarshalBinary.
const checkpointVersion uint32 = 2

// maxCheckpointEntryBytes membatasi ukuran satu entri metadata untuk
// mencegah alokasi berlebihan dari file yang bermusuhan.
const maxCheckpointEntryBytes = 1 << 30

// maxCheckpointFileBytes membatasi ukuran file checkpoint yang dibaca dari disk.
const maxCheckpointFileBytes int64 = 256 << 20

// Checkpoint adalah snapshot lengkap dari 상태 pelatihan: bobot model,
// status optimizer, status scheduler, progres pelatihan (epoch/step),
// learning rate, seed RNG, dan jumlah pemanggilan RNG untuk reproduksi state.
type Checkpoint struct {
	// Versi format checkpoint.
	Version uint32
	// Epoch pelatihan saat checkpoint disimpan (dimulai dari 1).
	Epoch int64
	// Langkah pelatihan (jumlah batch yang diproses).
	Step int64
	// Learning rate saat checkpoint disimpan.
	LearningRate float64
	// Seed RNG untuk reproduktivitas pelatihan.
	RNGSeed int64
	// Jumlah pemanggilan RNG sejak seeding (untuk merekonstruksi state RNG).
	RNGDrawCount int64
	// Langkah scheduler (learning rate scheduler) saat checkpoint disimpan.
	SchedulerStep int64
	// Learning rate scheduler saat checkpoint disimpan.
	SchedulerLR float64
	// Model menyimpan salinan parameter dan buffer model.
	Model *nn.StateDict
	// Optimizer menyimpan status optimizer yang di-encode (hasil MarshalState).
	Optimizer []byte
	// Metadata adalah pasangan kunci-nilai opsional untuk catatan pelatihan.
	Metadata map[string]string
}

// NewCheckpoint membentuk Checkpoint baru dengan model yang diberikan.
func NewCheckpoint(epoch, step int64, learningRate float64, rngSeed int64, model *nn.StateDict) *Checkpoint {
	return &Checkpoint{
		Version:      checkpointVersion,
		Epoch:        epoch,
		Step:         step,
		LearningRate: learningRate,
		RNGSeed:      rngSeed,
		Model:        model,
		Metadata:     make(map[string]string),
	}
}

// MarshalBinary menyandikan checkpoint menjadi format biner yang stabil.
// Format: magic(8) + version(4) + epoch(8) + step(8) + learningRate(8) +
// rngSeed(8) + rngDrawCount(8) + schedulerStep(8) + schedulerLR(8) +
// metadataCount(4) + metadata entries + modelLen(8) + model +
// optimizerLen(8) + optimizer.
func (c *Checkpoint) MarshalBinary() ([]byte, error) {
	if c == nil {
		return nil, errs.ErrInvalidArgument
	}
	if c.Model == nil {
		return nil, fmt.Errorf("%w: model state is required", errs.ErrInvalidArgument)
	}

	modelBytes, err := c.Model.MarshalBinary()
	if err != nil {
		return nil, err
	}
	if len(modelBytes) > maxCheckpointEntryBytes {
		return nil, errs.ErrShapeOverflow
	}
	if uint64(len(c.Optimizer)) > uint64(maxCheckpointEntryBytes) {
		return nil, errs.ErrShapeOverflow
	}

	metadata := c.Metadata
	if metadata == nil {
		metadata = make(map[string]string)
	}
	names := make([]string, 0, len(metadata))
	for name := range metadata {
		names = append(names, name)
	}
	sortStrings(names)

	buffer := make([]byte, 0, 256)
	buffer = append(buffer, checkpointMagic[:]...)
	buffer = appendUint32(buffer, c.Version)
	buffer = appendInt64(buffer, c.Epoch)
	buffer = appendInt64(buffer, c.Step)
	buffer = appendFloat64(buffer, c.LearningRate)
	buffer = appendInt64(buffer, c.RNGSeed)
	buffer = appendInt64(buffer, c.RNGDrawCount)
	buffer = appendInt64(buffer, c.SchedulerStep)
	buffer = appendFloat64(buffer, c.SchedulerLR)

	buffer = appendUint32(buffer, uint32(len(names)))
	for _, name := range names {
		value := metadata[name]
		if uint64(len(name)) > uint64(maxCheckpointEntryBytes) || uint64(len(value)) > uint64(maxCheckpointEntryBytes) {
			return nil, errs.ErrShapeOverflow
		}
		buffer = appendUint32(buffer, uint32(len(name)))
		buffer = append(buffer, name...)
		buffer = appendUint32(buffer, uint32(len(value)))
		buffer = append(buffer, value...)
	}

	buffer = appendUint64(buffer, uint64(len(modelBytes)))
	buffer = append(buffer, modelBytes...)

	buffer = appendUint64(buffer, uint64(len(c.Optimizer)))
	buffer = append(buffer, c.Optimizer...)

	return buffer, nil
}

// UnmarshalBinary mendekode checkpoint dari format biner dan memvalidasi
// versi, magic, serta konsistensi semua entri. Receiver harus nol atau sudah
// ditutup.
func (c *Checkpoint) UnmarshalBinary(data []byte) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	// Versi 1 tidak memiliki rngDrawCount, schedulerStep, dan schedulerLR.
	// Minimal untuk versi 1: magic(8) + version(4) + epoch(8) + step(8) +
	// learningRate(8) + rngSeed(8).
	minV1Len := len(checkpointMagic) + 4 + 8 + 8 + 8 + 8
	// Minimal untuk versi 2: minV1 + rngDrawCount(8) + schedulerStep(8) +
	// schedulerLR(8).
	minV2Len := minV1Len + 8 + 8 + 8
	if len(data) < minV1Len {
		return errs.ErrInvalidSerialization
	}
	for index, item := range checkpointMagic {
		if data[index] != item {
			return fmt.Errorf("%w: invalid checkpoint magic", errs.ErrInvalidSerialization)
		}
	}
	offset := len(checkpointMagic)
	version := binary.LittleEndian.Uint32(data[offset : offset+4])
	offset += 4
	if version != checkpointVersion && version != 1 {
		return fmt.Errorf("%w: checkpoint version %d, supported %d and 1", errs.ErrUnsupportedSerializationVersion, version, checkpointVersion)
	}

	epoch := int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	step := int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	learningRate := math.Float64frombits(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8
	rngSeed := int64(binary.LittleEndian.Uint64(data[offset:]))
	offset += 8

	var rngDrawCount int64
	var schedulerStep int64
	var schedulerLR float64
	if version == checkpointVersion {
		if len(data) < minV2Len {
			return errs.ErrInvalidSerialization
		}
		rngDrawCount = int64(binary.LittleEndian.Uint64(data[offset:]))
		offset += 8
		schedulerStep = int64(binary.LittleEndian.Uint64(data[offset:]))
		offset += 8
		schedulerLR = math.Float64frombits(binary.LittleEndian.Uint64(data[offset:]))
		offset += 8
	}

	if offset+4 > len(data) {
		return errs.ErrInvalidSerialization
	}
	metadataCount := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if int64(metadataCount) > int64(len(data)-offset) {
		return errs.ErrInvalidSerialization
	}
	metadata := make(map[string]string, metadataCount)
	for index := 0; index < metadataCount; index++ {
		name, next, err := decodeString(data, offset)
		if err != nil {
			return err
		}
		offset = next
		value, next, err := decodeString(data, offset)
		if err != nil {
			return err
		}
		offset = next
		metadata[name] = value
	}

	if offset+8 > len(data) {
		return errs.ErrInvalidSerialization
	}
	modelLength := binary.LittleEndian.Uint64(data[offset:])
	offset += 8
	if modelLength == 0 || modelLength > uint64(maxCheckpointEntryBytes) || modelLength > uint64(len(data)-offset) {
		return errs.ErrInvalidSerialization
	}
	model := new(nn.StateDict)
	if err := model.UnmarshalBinary(data[offset : offset+int(modelLength)]); err != nil {
		return err
	}
	offset += int(modelLength)

	if offset+8 > len(data) {
		return errs.ErrInvalidSerialization
	}
	optimizerLength := binary.LittleEndian.Uint64(data[offset:])
	offset += 8
	if optimizerLength > uint64(maxCheckpointEntryBytes) || optimizerLength > uint64(len(data)-offset) {
		return errs.ErrInvalidSerialization
	}
	optimizer := make([]byte, optimizerLength)
	copy(optimizer, data[offset:offset+int(optimizerLength)])
	offset += int(optimizerLength)

	if offset != len(data) {
		return errs.ErrInvalidSerialization
	}

	c.Version = version
	c.Epoch = epoch
	c.Step = step
	c.LearningRate = learningRate
	c.RNGSeed = rngSeed
	c.RNGDrawCount = rngDrawCount
	c.SchedulerStep = schedulerStep
	c.SchedulerLR = schedulerLR
	c.Model = model
	c.Optimizer = optimizer
	c.Metadata = metadata
	return nil
}

// Save menyimpan checkpoint ke file secara atomic: tulis ke file sementara di
// direktori yang sama, lalu rename. Jika gagal, file sementara dibersihkan.
func (c *Checkpoint) Save(path string) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	data, err := c.MarshalBinary()
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".checkpoint-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// Load membaca checkpoint dari file dan memvalidasi formatnya.
func Load(path string) (*Checkpoint, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() > maxCheckpointFileBytes {
		return nil, fmt.Errorf("%w: checkpoint file exceeds %d bytes", errs.ErrInvalidArgument, maxCheckpointFileBytes)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxCheckpointFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxCheckpointFileBytes {
		return nil, fmt.Errorf("%w: checkpoint file exceeds %d bytes", errs.ErrInvalidArgument, maxCheckpointFileBytes)
	}
	c := &Checkpoint{}
	if err := c.UnmarshalBinary(data); err != nil {
		return nil, err
	}
	return c, nil
}

// MetadataEntry adalah satu pasang kunci-nilai metadata checkpoint.
type MetadataEntry struct {
	Name  string
	Value string
}

// sortStrings mengurutkan slice string secara leksikografis (in-place).
func sortStrings(names []string) {
	for i := 0; i < len(names); i++ {
		for j := i + 1; j < len(names); j++ {
			if names[j] < names[i] {
				names[i], names[j] = names[j], names[i]
			}
		}
	}
}

// decodeString membaca string dengan panjang uint32 dari data pada offset.
func decodeString(data []byte, offset int) (string, int, error) {
	if offset+4 > len(data) {
		return "", 0, errs.ErrInvalidSerialization
	}
	length := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if length < 1 || length > len(data)-offset {
		return "", 0, errs.ErrInvalidSerialization
	}
	name := string(data[offset : offset+length])
	return name, offset + length, nil
}

// appendUint32 menambahkan uint32 little-endian ke buffer.
func appendUint32(buffer []byte, value uint32) []byte {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], value)
	return append(buffer, encoded[:]...)
}

// appendUint64 menambahkan uint64 little-endian ke buffer.
func appendUint64(buffer []byte, value uint64) []byte {
	var encoded [8]byte
	binary.LittleEndian.PutUint64(encoded[:], value)
	return append(buffer, encoded[:]...)
}

// appendInt64 menambahkan int64 little-endian ke buffer.
func appendInt64(buffer []byte, value int64) []byte {
	return appendUint64(buffer, uint64(value))
}

// appendFloat64 menambahkan float64 little-endian ke buffer.
func appendFloat64(buffer []byte, value float64) []byte {
	return appendUint64(buffer, math.Float64bits(value))
}

// WithMetadata menambahkan entri metadata ke checkpoint dan mengembalikan
// checkpoint itu sendiri untuk pengaitan (chaining).
func (c *Checkpoint) WithMetadata(name, value string) *Checkpoint {
	if c.Metadata == nil {
		c.Metadata = make(map[string]string)
	}
	c.Metadata[name] = value
	return c
}

// CheckpointOption adalah opsi opsi untuk konfigurasi checkpoint.
type CheckpointOption func(*Checkpoint) error
