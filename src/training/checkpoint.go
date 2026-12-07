// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// dan checkpoint untuk P8 (Training & Inference Runtime).
package training

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// checkpointMagic adalah identifikasi file checkpoint GoTorch.
var checkpointMagic = [8]byte{'G', 'O', 'T', 'C', 'K', 'P', 'T', '0'}

// checkpointVersion adalah versi format checkpoint saat ini. Setiap perubahan
// yang tidak kompatibel mundur harus meningkatkan versi ini dan menambahkan
// logika migrasi di UnmarshalBinary. Versi 1 adalah layout asli (tanpa field
// RNG draw/scheduler); versi 2 menambah skalar tersebut; versi 3 menambah
// state scheduler/sampler, identitas terdistribusi, dan trailer checksum
// SHA-256. MarshalBinary menulis layout sesuai Version struct (0 berarti
// versi saat ini), sehingga versi tidak dikenal tetap termarshal dan
// ditolak oleh UnmarshalBinary.
const checkpointVersion uint32 = 3

// minCheckpointVersion adalah versi format checkpoint terlama yang masih
// dapat dibaca.
const minCheckpointVersion uint32 = 1

// maxCheckpointEntryBytes membatasi ukuran satu entri metadata untuk
// mencegah alokasi berlebihan dari file yang bermusuhan.
const maxCheckpointEntryBytes = 1 << 30

// maxCheckpointFileBytes membatasi ukuran file checkpoint yang dibaca dari disk.
const maxCheckpointFileBytes int64 = 256 << 20

// Batas ukuran field-format v3. State scheduler/sampler bawaan berukuran
// kecil; batas ini hanya pagar terhadap file bermusuhan.
const (
	maxSchedulerStateBytes  = 16 << 20
	maxSamplerStateBytes    = 16 << 20
	maxCheckpointRunIDBytes = 256
)

// Checkpoint adalah snapshot lengkap dari status pelatihan: bobot model,
// status optimizer, status scheduler (skalar dan, pada format v3, state
// terenkode), progres pelatihan (epoch/step), learning rate, seed RNG, dan
// jumlah draw RNG untuk reproduksi state secara persis.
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
	// RNGDrawCount adalah jumlah draw primitif RNG sejak seeding, dengan
	// semantik paket rng.Generator: setiap panggilan Uint64 dihitung satu
	// dan seluruh metode turunannya dibangun dari primitif itu, sehingga
	// fast-forward sejumlah ini mereproduksi aliran secara persis.
	RNGDrawCount int64
	// SchedulerStep adalah langkah scheduler saat checkpoint disimpan
	// (skalar kompatibilitas; state penuh ada di SchedulerState pada v3).
	SchedulerStep int64
	// SchedulerLR adalah learning rate scheduler saat checkpoint disimpan.
	SchedulerLR float64
	// Model menyimpan salinan parameter dan buffer model.
	Model *nn.StateDict
	// Optimizer menyimpan status optimizer yang di-encode (hasil MarshalState).
	Optimizer []byte
	// SchedulerState adalah state scheduler terenkode
	// (optim.StatefulScheduler.MarshalState). Kosong pada checkpoint v1/v2.
	SchedulerState []byte
	// SamplerState adalah state sampler terenkode
	// (data.StatefulSampler.MarshalState). Kosong berarti tidak direkam.
	SamplerState []byte
	// RunID adalah identitas run terdistribusi. Kosong berarti proses tunggal.
	RunID string
	// Rank adalah rank worker dalam world. Hanya bermakna bila WorldSize > 0.
	Rank uint32
	// WorldSize adalah jumlah worker dalam world; 0 berarti proses tunggal.
	WorldSize uint32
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

// MarshalBinary menyandikan checkpoint menjadi format biner yang stabil
// sesuai Version struct (0 berarti format saat ini, checkpointVersion):
//
//	magic(8) + version(4) + epoch(8) + step(8) + learningRate(8) + rngSeed(8)
//	+ [v2+] rngDrawCount(8) + schedulerStep(8) + schedulerLR(8)
//	+ metadataCount(4) + metadata entries
//	+ modelLen(8) + model + optimizerLen(8) + optimizer
//	+ [v3] schedulerStateLen(8) + schedulerState
//	+ [v3] samplerStateLen(8) + samplerState
//	+ [v3] runIDLen(4) + runID + rank(4) + worldSize(4)
//	+ [v3] sha256(seluruh byte sebelumnya)
//
// Field v3 hanya ditulis pada versi saat ini; menulis versi lama secara
// eksplisit mempertahankan kompatibilitas fixture lama. Versi yang lebih
// baru dari yang didukung tetap termarshal agar dapat ditolak pembaca.
func (c *Checkpoint) MarshalBinary() ([]byte, error) {
	if c == nil {
		return nil, errs.ErrInvalidArgument
	}
	if c.Model == nil {
		return nil, fmt.Errorf("%w: model state is required", errs.ErrInvalidArgument)
	}

	version := c.Version
	if version == 0 {
		version = checkpointVersion
	}
	current := version == checkpointVersion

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
	if current {
		if uint64(len(c.SchedulerState)) > maxSchedulerStateBytes ||
			uint64(len(c.SamplerState)) > maxSamplerStateBytes ||
			uint64(len(c.RunID)) > maxCheckpointRunIDBytes {
			return nil, errs.ErrShapeOverflow
		}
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
	buffer = appendUint32(buffer, version)
	buffer = appendInt64(buffer, c.Epoch)
	buffer = appendInt64(buffer, c.Step)
	buffer = appendFloat64(buffer, c.LearningRate)
	buffer = appendInt64(buffer, c.RNGSeed)
	if version >= 2 {
		buffer = appendInt64(buffer, c.RNGDrawCount)
		buffer = appendInt64(buffer, c.SchedulerStep)
		buffer = appendFloat64(buffer, c.SchedulerLR)
	}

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

	if current {
		buffer = appendUint64(buffer, uint64(len(c.SchedulerState)))
		buffer = append(buffer, c.SchedulerState...)
		buffer = appendUint64(buffer, uint64(len(c.SamplerState)))
		buffer = append(buffer, c.SamplerState...)
		buffer = appendUint32(buffer, uint32(len(c.RunID)))
		buffer = append(buffer, c.RunID...)
		buffer = appendUint32(buffer, c.Rank)
		buffer = appendUint32(buffer, c.WorldSize)
		checksum := sha256.Sum256(buffer)
		buffer = append(buffer, checksum[:]...)
	}

	if uint64(len(buffer)) > uint64(maxCheckpointFileBytes) {
		return nil, errs.ErrShapeOverflow
	}
	return buffer, nil
}

// UnmarshalBinary mendekode checkpoint dari format biner dan memvalidasi
// versi, magic, checksum (versi saat ini), serta konsistensi semua entri.
// Receiver hanya berubah setelah seluruh payload lolos validasi, sehingga
// kegagalan dekode tidak meninggalkan receiver terisi sebagian. Versi 1
// dan 2 dibaca sebagai migrasi: field yang belum ada pada versi tersebut
// dibiarkan nol; versi lebih baru dari yang didukung ditolak dengan
// errs.ErrUnsupportedSerializationVersion.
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
	if version < minCheckpointVersion || version > checkpointVersion {
		return fmt.Errorf("%w: checkpoint version %d, supported %d..%d", errs.ErrUnsupportedSerializationVersion, version, minCheckpointVersion, checkpointVersion)
	}

	// Versi saat ini terverifikasi integritasnya sebelum field apa pun
	// dipercaya: trailer 32 byte terakhir adalah SHA-256 seluruh payload.
	body := data
	if version == checkpointVersion {
		if len(data) < minV2Len+sha256.Size {
			return errs.ErrInvalidSerialization
		}
		payload := data[:len(data)-sha256.Size]
		trailer := data[len(data)-sha256.Size:]
		sum := sha256.Sum256(payload)
		if subtle.ConstantTimeCompare(sum[:], trailer) != 1 {
			return fmt.Errorf("%w: checkpoint checksum mismatch", errs.ErrInvalidSerialization)
		}
		body = payload
	}

	epoch := int64(binary.LittleEndian.Uint64(body[offset:]))
	offset += 8
	step := int64(binary.LittleEndian.Uint64(body[offset:]))
	offset += 8
	learningRate := math.Float64frombits(binary.LittleEndian.Uint64(body[offset:]))
	offset += 8
	rngSeed := int64(binary.LittleEndian.Uint64(body[offset:]))
	offset += 8

	var rngDrawCount int64
	var schedulerStep int64
	var schedulerLR float64
	if version >= 2 {
		if len(body) < minV2Len {
			return errs.ErrInvalidSerialization
		}
		rngDrawCount = int64(binary.LittleEndian.Uint64(body[offset:]))
		offset += 8
		schedulerStep = int64(binary.LittleEndian.Uint64(body[offset:]))
		offset += 8
		schedulerLR = math.Float64frombits(binary.LittleEndian.Uint64(body[offset:]))
		offset += 8
	}

	if offset+4 > len(body) {
		return errs.ErrInvalidSerialization
	}
	metadataCount := int(binary.LittleEndian.Uint32(body[offset:]))
	offset += 4
	// Setiap entri metadata minimal dua string ter-length-prefix (8 byte),
	// jadi count yang melebihi sisa byte/8 tidak mungkin valid.
	if int64(metadataCount) > int64(len(body)-offset)/8 {
		return errs.ErrInvalidSerialization
	}
	metadataHint := metadataCount
	if metadataHint > 1024 {
		metadataHint = 1024
	}
	metadata := make(map[string]string, metadataHint)
	for index := 0; index < metadataCount; index++ {
		name, next, err := decodeString(body, offset)
		if err != nil {
			return err
		}
		offset = next
		value, next, err := decodeString(body, offset)
		if err != nil {
			return err
		}
		offset = next
		metadata[name] = value
	}

	if offset+8 > len(body) {
		return errs.ErrInvalidSerialization
	}
	modelLength := binary.LittleEndian.Uint64(body[offset:])
	offset += 8
	if modelLength == 0 || modelLength > uint64(maxCheckpointEntryBytes) || modelLength > uint64(len(body)-offset) {
		return errs.ErrInvalidSerialization
	}
	model := new(nn.StateDict)
	if err := model.UnmarshalBinary(body[offset : offset+int(modelLength)]); err != nil {
		return err
	}
	offset += int(modelLength)

	if offset+8 > len(body) {
		return errs.ErrInvalidSerialization
	}
	optimizerLength := binary.LittleEndian.Uint64(body[offset:])
	offset += 8
	if optimizerLength > uint64(maxCheckpointEntryBytes) || optimizerLength > uint64(len(body)-offset) {
		return errs.ErrInvalidSerialization
	}
	optimizer := make([]byte, optimizerLength)
	copy(optimizer, body[offset:offset+int(optimizerLength)])
	offset += int(optimizerLength)

	var schedulerState, samplerState []byte
	var runID string
	var rank, worldSize uint32
	if version == checkpointVersion {
		var err error
		schedulerState, offset, err = decodeBoundedBytes(body, offset, maxSchedulerStateBytes)
		if err != nil {
			return err
		}
		samplerState, offset, err = decodeBoundedBytes(body, offset, maxSamplerStateBytes)
		if err != nil {
			return err
		}
		if offset+4 > len(body) {
			return errs.ErrInvalidSerialization
		}
		runIDLen := binary.LittleEndian.Uint32(body[offset:])
		offset += 4
		if runIDLen > maxCheckpointRunIDBytes || uint64(runIDLen) > uint64(len(body)-offset) {
			return errs.ErrInvalidSerialization
		}
		runID = string(body[offset : offset+int(runIDLen)])
		offset += int(runIDLen)
		if offset+4 > len(body) {
			return errs.ErrInvalidSerialization
		}
		rank = binary.LittleEndian.Uint32(body[offset:])
		offset += 4
		if offset+4 > len(body) {
			return errs.ErrInvalidSerialization
		}
		worldSize = binary.LittleEndian.Uint32(body[offset:])
		offset += 4
	}

	if offset != len(body) {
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
	c.SchedulerState = schedulerState
	c.SamplerState = samplerState
	c.RunID = runID
	c.Rank = rank
	c.WorldSize = worldSize
	c.Metadata = metadata
	return nil
}
