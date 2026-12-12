package distributed

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func collectiveElementSize(code uint8) (int, error) {
	switch code {
	case collectiveDTypeFloat32:
		return 4, nil
	case collectiveDTypeFloat64:
		return 8, nil
	case collectiveDTypeRaw:
		return 1, nil
	default:
		return 0, fmt.Errorf("%w: unknown collective dtype %d", errs.ErrInvalidSerialization, code)
	}
}

type collectiveAssembler struct {
	header collectiveWireHeader
	chunks map[uint16][]byte
}

func (e *NetworkCollectiveEngine) newAssembler(header collectiveWireHeader) (*collectiveAssembler, error) {
	if int64(header.TotalBytes) > e.cfg.Limits.MaxTensorBytes {
		return nil, &ResourceLimitError{
			Limit:   "tensor_bytes",
			Actual:  int64(header.TotalBytes),
			Allowed: e.cfg.Limits.MaxTensorBytes,
		}
	}
	elementSize, err := collectiveElementSize(header.DType)
	if err != nil {
		return nil, err
	}
	if int64(header.TotalBytes)%int64(elementSize) != 0 {
		return nil, fmt.Errorf("%w: tensor bytes %d not divisible by element size %d", errs.ErrInvalidSerialization, header.TotalBytes, elementSize)
	}
	elements := int64(header.TotalBytes) / int64(elementSize)
	if elements > e.cfg.Limits.MaxTensorElements {
		return nil, &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  elements,
			Allowed: e.cfg.Limits.MaxTensorElements,
		}
	}
	// Jangan mengalokasikan TotalBytes dari header belum tepercaya:
	// satu chunk pertama dapat mendeklarasikan tensor sebesar batas
	// konfigurasi dan menahan alokasi penuh sampai timeout kolektif.
	// Chunk disimpan apa adanya dan buffer utuh hanya dibuat saat
	// semua chunk diterima (jumlah byte diterima <= TotalBytes).
	assembler := &collectiveAssembler{header: header, chunks: make(map[uint16][]byte)}
	return assembler, nil
}

func (a *collectiveAssembler) add(header collectiveWireHeader, chunk []byte) error {
	if header.TotalBytes != a.header.TotalBytes || header.ChunkCount != a.header.ChunkCount ||
		header.DType != a.header.DType || header.ChunkSize != a.header.ChunkSize {
		return fmt.Errorf("%w: inconsistent collective chunk metadata", errs.ErrInvalidSerialization)
	}
	if header.ChunkIndex >= a.header.ChunkCount {
		return fmt.Errorf("%w: collective chunk index %d outside count %d", errs.ErrInvalidSerialization, header.ChunkIndex, a.header.ChunkCount)
	}
	if _, dup := a.chunks[header.ChunkIndex]; dup {
		return fmt.Errorf("%w: duplicate collective chunk %d", errs.ErrInvalidSerialization, header.ChunkIndex)
	}
	offset := uint64(header.ChunkIndex) * uint64(header.ChunkSize)
	end := offset + uint64(len(chunk))
	if uint64(len(chunk)) > uint64(header.ChunkSize) || end > uint64(a.header.TotalBytes) {
		return fmt.Errorf("%w: collective chunk slice outside declared tensor", errs.ErrInvalidSerialization)
	}
	a.chunks[header.ChunkIndex] = append([]byte(nil), chunk...)
	return nil
}

func (a *collectiveAssembler) complete() bool {
	return a.header.ChunkCount == 0 || uint16(len(a.chunks)) == a.header.ChunkCount
}

func (a *collectiveAssembler) tensor() (*Tensor, error) {
	name, err := collectiveDTypeName(a.header.DType)
	if err != nil {
		return nil, err
	}
	elementSize, err := collectiveElementSize(a.header.DType)
	if err != nil {
		return nil, err
	}
	data := make([]byte, int(a.header.TotalBytes))
	for idx, chunk := range a.chunks {
		offset := int(idx) * int(a.header.ChunkSize)
		copy(data[offset:offset+len(chunk)], chunk)
	}
	if data == nil {
		data = []byte{}
	}
	return &Tensor{
		Data:  data,
		DType: name,
		Shape: []int64{int64(len(data)) / int64(elementSize)},
	}, nil
}

// collect menerima satu tensor dari setiap rank yang diminta. Pesan harus
// memiliki sequence dan operasi yang sama; pesan lain dianggap pelanggaran
// protokol karena operasi kolektif bersifat serial dan ordered.
func (e *NetworkCollectiveEngine) collect(ctx context.Context, seq uint64, op CollectiveType, ranks []uint32) ([]*Tensor, error) {
	tensors := make([]*Tensor, e.cfg.WorldSize)
	assemblers := make([]*collectiveAssembler, e.cfg.WorldSize)
	wanted := make(map[uint32]struct{}, len(ranks))
	for _, rank := range ranks {
		wanted[rank] = struct{}{}
	}
	remaining := len(ranks)
	for remaining > 0 {
		msg, err := e.nextMessage(ctx, seq)
		if err != nil {
			return nil, fmt.Errorf("collective %s receive: %w", op, err)
		}
		if err := e.validateMessage(msg); err != nil {
			return nil, err
		}
		if msg.Sequence != seq {
			return nil, fmt.Errorf("%w: collective %s got sequence %d, want %d", errs.ErrInvalidSerialization, op, msg.Sequence, seq)
		}
		header, chunk, err := decodeCollectivePayload(msg.Payload)
		if err != nil {
			return nil, err
		}
		if header.Op != op {
			return nil, fmt.Errorf("%w: collective got %s data while expecting %s", errs.ErrInvalidSerialization, header.Op, op)
		}
		if header.Kind != collectiveMessageData {
			return nil, fmt.Errorf("%w: collective got non-data message for %s", errs.ErrInvalidSerialization, op)
		}
		if _, ok := wanted[msg.Rank]; !ok {
			return nil, fmt.Errorf("%w: collective %s got data from unexpected rank %d", errs.ErrInvalidSerialization, op, msg.Rank)
		}
		if tensors[msg.Rank] != nil {
			return nil, fmt.Errorf("%w: collective %s got duplicate tensor from rank %d", errs.ErrInvalidSerialization, op, msg.Rank)
		}
		assembler := assemblers[msg.Rank]
		if assembler == nil {
			assembler, err = e.newAssembler(header)
			if err != nil {
				return nil, err
			}
			assemblers[msg.Rank] = assembler
		}
		if header.TotalBytes > 0 {
			if err := assembler.add(header, chunk); err != nil {
				return nil, err
			}
		}
		if assembler.complete() {
			tensor, err := assembler.tensor()
			if err != nil {
				return nil, err
			}
			tensors[msg.Rank] = tensor
			remaining--
		}
	}
	return tensors, nil
}

// collectAcks menunggu acknowledgement broadcast dari setiap rank yang diminta.
func (e *NetworkCollectiveEngine) collectAcks(ctx context.Context, seq uint64, op CollectiveType, ranks []uint32) error {
	pending := make(map[uint32]struct{}, len(ranks))
	for _, rank := range ranks {
		pending[rank] = struct{}{}
	}
	for len(pending) > 0 {
		msg, err := e.nextMessage(ctx, seq)
		if err != nil {
			return fmt.Errorf("collective %s ack receive: %w", op, err)
		}
		if err := e.validateMessage(msg); err != nil {
			return err
		}
		if msg.Sequence != seq {
			return fmt.Errorf("%w: collective %s got ack sequence %d, want %d", errs.ErrInvalidSerialization, op, msg.Sequence, seq)
		}
		header, _, err := decodeCollectivePayload(msg.Payload)
		if err != nil {
			return err
		}
		if header.Op != op || header.Kind != collectiveMessageAck {
			return fmt.Errorf("%w: collective %s got invalid ack", errs.ErrInvalidSerialization, op)
		}
		if _, ok := pending[msg.Rank]; !ok {
			return fmt.Errorf("%w: collective %s got unexpected ack from rank %d", errs.ErrInvalidSerialization, op, msg.Rank)
		}
		delete(pending, msg.Rank)
	}
	return nil
}
