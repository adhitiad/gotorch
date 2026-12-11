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

	// Versi >= 3 terverifikasi integritasnya sebelum field apa pun
	// dipercaya: trailer 32 byte terakhir adalah SHA-256 seluruh payload.
	body := data
	if version >= 3 {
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
	if epoch < 0 || step < 0 {
		return fmt.Errorf("%w: checkpoint epoch/step negatif: %d/%d", errs.ErrInvalidSerialization, epoch, step)
	}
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

	var schedulerState, samplerState, adapterState []byte
	var runID string
	var rank, worldSize uint32
	if version >= 3 {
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
		if version >= 4 {
			var err error
			adapterState, offset, err = decodeBoundedBytes(body, offset, maxAdapterStateBytes)
			if err != nil {
				return err
			}
		}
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
	c.AdapterState = adapterState
	c.RunID = runID
	c.Rank = rank
	c.WorldSize = worldSize
	c.Metadata = metadata
	return nil
}
