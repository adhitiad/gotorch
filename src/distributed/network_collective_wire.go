package distributed

import (
	"encoding/binary"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	collectiveWireMagic   = 0x47
	collectiveWireVersion = 1
	// collectiveHeaderBytes adalah ukuran header wire kolektif:
	// magic(1) version(1) op(1) kind(1) chunkIndex(2) chunkCount(2)
	// totalBytes(4) dtype(1) chunkSize(4).
	collectiveHeaderBytes = 17
	collectiveChunkBytes  = 64 << 10
)

type collectiveMessageKind uint8

const (
	collectiveMessageData collectiveMessageKind = iota + 1
	collectiveMessageAck
)

const (
	collectiveDTypeInvalid uint8 = 0
	collectiveDTypeFloat32 uint8 = 1
	collectiveDTypeFloat64 uint8 = 2
	collectiveDTypeRaw     uint8 = 3
)

type collectiveWireHeader struct {
	Op         CollectiveType
	Kind       collectiveMessageKind
	ChunkIndex uint16
	ChunkCount uint16
	TotalBytes uint32
	DType      uint8
	ChunkSize  uint32
}

func encodeCollectivePayload(header collectiveWireHeader, data []byte) []byte {
	payload := make([]byte, collectiveHeaderBytes+len(data))
	payload[0] = collectiveWireMagic
	payload[1] = collectiveWireVersion
	payload[2] = byte(header.Op)
	payload[3] = byte(header.Kind)
	binary.LittleEndian.PutUint16(payload[4:6], header.ChunkIndex)
	binary.LittleEndian.PutUint16(payload[6:8], header.ChunkCount)
	binary.LittleEndian.PutUint32(payload[8:12], header.TotalBytes)
	payload[12] = header.DType
	binary.LittleEndian.PutUint32(payload[13:17], header.ChunkSize)
	copy(payload[collectiveHeaderBytes:], data)
	return payload
}

func decodeCollectivePayload(payload []byte) (collectiveWireHeader, []byte, error) {
	if len(payload) < collectiveHeaderBytes {
		return collectiveWireHeader{}, nil, fmt.Errorf("%w: collective payload too short", errs.ErrInvalidSerialization)
	}
	if payload[0] != collectiveWireMagic || payload[1] != collectiveWireVersion {
		return collectiveWireHeader{}, nil, fmt.Errorf("%w: unsupported collective wire header", errs.ErrInvalidSerialization)
	}
	header := collectiveWireHeader{
		Op:         CollectiveType(payload[2]),
		Kind:       collectiveMessageKind(payload[3]),
		ChunkIndex: binary.LittleEndian.Uint16(payload[4:6]),
		ChunkCount: binary.LittleEndian.Uint16(payload[6:8]),
		TotalBytes: binary.LittleEndian.Uint32(payload[8:12]),
		DType:      payload[12],
		ChunkSize:  binary.LittleEndian.Uint32(payload[13:17]),
	}
	if header.Op < CollectiveTypeBroadcast || header.Op > CollectiveTypeReduceScatter {
		return collectiveWireHeader{}, nil, fmt.Errorf("%w: unknown collective operation %d", errs.ErrInvalidSerialization, header.Op)
	}
	if header.DType < collectiveDTypeFloat32 || header.DType > collectiveDTypeRaw {
		return collectiveWireHeader{}, nil, fmt.Errorf("%w: unknown collective dtype %d", errs.ErrInvalidSerialization, header.DType)
	}
	data := payload[collectiveHeaderBytes:]
	switch header.Kind {
	case collectiveMessageAck:
		if header.TotalBytes != 0 || header.ChunkCount != 0 || header.ChunkIndex != 0 ||
			header.ChunkSize != 0 || len(data) != 0 {
			return collectiveWireHeader{}, nil, fmt.Errorf("%w: malformed collective ack", errs.ErrInvalidSerialization)
		}
	case collectiveMessageData:
		if header.TotalBytes == 0 {
			if header.ChunkCount != 0 || header.ChunkIndex != 0 || header.ChunkSize != 0 || len(data) != 0 {
				return collectiveWireHeader{}, nil, fmt.Errorf("%w: malformed empty collective payload", errs.ErrInvalidSerialization)
			}
			break
		}
		if header.ChunkCount == 0 || header.ChunkIndex >= header.ChunkCount || header.ChunkSize == 0 || len(data) == 0 {
			return collectiveWireHeader{}, nil, fmt.Errorf("%w: malformed collective chunk header", errs.ErrInvalidSerialization)
		}
		offset := uint64(header.ChunkIndex) * uint64(header.ChunkSize)
		if offset >= uint64(header.TotalBytes) {
			return collectiveWireHeader{}, nil, fmt.Errorf("%w: collective chunk offset out of range", errs.ErrInvalidSerialization)
		}
		remaining := uint64(header.TotalBytes) - offset
		want := uint64(header.ChunkSize)
		if remaining < want {
			want = remaining
		}
		if uint64(len(data)) != want {
			return collectiveWireHeader{}, nil, fmt.Errorf("%w: collective chunk length %d, want %d", errs.ErrInvalidSerialization, len(data), want)
		}
	default:
		return collectiveWireHeader{}, nil, fmt.Errorf("%w: unknown collective message kind %d", errs.ErrInvalidSerialization, header.Kind)
	}
	return header, data, nil
}
