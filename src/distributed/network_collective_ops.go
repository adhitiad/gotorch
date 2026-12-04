package distributed

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Broadcast mengirim tensor dari root ke semua rank. Rank non-root boleh
// mengirim tensor nil karena hasilnya diterima dari root.
func (e *NetworkCollectiveEngine) Broadcast(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if root >= e.cfg.WorldSize {
		return nil, fmt.Errorf("%w: root %d must be less than world size %d", errs.ErrInvalidDistributedID, root, e.cfg.WorldSize)
	}
	isRoot := e.cfg.Rank == root
	if isRoot {
		if err := e.validateTensor(tensor); err != nil {
			return nil, err
		}
	}
	return e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		if isRoot {
			if err := e.sendToPeers(opCtx, seq, CollectiveTypeBroadcast, tensor); err != nil {
				return nil, err
			}
			if err := e.collectAcks(opCtx, seq, CollectiveTypeBroadcast, e.peerRanks); err != nil {
				return nil, err
			}
			return tensor, nil
		}
		byRank, err := e.collect(opCtx, seq, CollectiveTypeBroadcast, []uint32{root})
		if err != nil {
			return nil, err
		}
		received := byRank[root]
		code, _, err := collectiveDType(received.DType)
		if err != nil {
			return nil, err
		}
		if err := e.sendAck(opCtx, seq, CollectiveTypeBroadcast, e.cfg.Workers[root], code); err != nil {
			return nil, err
		}
		return received, nil
	})
}

// AllReduce menjumlahkan tensor dari semua rank. Hasil bukan rata-rata.
func (e *NetworkCollectiveEngine) AllReduce(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if err := e.validateTensor(tensor); err != nil {
		return nil, err
	}
	if _, _, err := e.requireReducible(tensor); err != nil {
		return nil, err
	}
	return e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		byRank, err := e.exchange(opCtx, seq, CollectiveTypeAllReduce, tensor)
		if err != nil {
			return nil, err
		}
		data, err := reduceCollectiveData(e.cfg.Rank, e.cfg.WorldSize, tensor.DType, tensor, byRank)
		if err != nil {
			return nil, err
		}
		return &Tensor{Data: data, DType: tensor.DType, Shape: append([]int64(nil), tensor.Shape...)}, nil
	})
}

// AllGather menggabungkan tensor semua rank menurut urutan rank.
func (e *NetworkCollectiveEngine) AllGather(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if err := e.validateTensor(tensor); err != nil {
		return nil, err
	}
	elementSize, err := collectiveElementSizeFromName(tensor.DType)
	if err != nil {
		return nil, err
	}
	return e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		byRank, err := e.exchange(opCtx, seq, CollectiveTypeAllGather, tensor)
		if err != nil {
			return nil, err
		}
		return e.gatherCollectiveData(tensor, byRank, elementSize)
	})
}

// ReduceScatter menjumlahkan tensor semua rank lalu mengembalikan bagian rank ini.
func (e *NetworkCollectiveEngine) ReduceScatter(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if err := e.validateTensor(tensor); err != nil {
		return nil, err
	}
	_, elementSize, err := e.requireReducible(tensor)
	if err != nil {
		return nil, err
	}
	segmentUnit := int64(elementSize) * int64(e.cfg.WorldSize)
	if segmentUnit == 0 || int64(len(tensor.Data))%segmentUnit != 0 {
		return nil, fmt.Errorf("%w: tensor bytes %d not divisible by %d ranks of %d-byte elements", errs.ErrInvalidArgument, len(tensor.Data), e.cfg.WorldSize, elementSize)
	}
	return e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		byRank, err := e.exchange(opCtx, seq, CollectiveTypeReduceScatter, tensor)
		if err != nil {
			return nil, err
		}
		reduced, err := reduceCollectiveData(e.cfg.Rank, e.cfg.WorldSize, tensor.DType, tensor, byRank)
		if err != nil {
			return nil, err
		}
		segmentBytes := len(reduced) / int(e.cfg.WorldSize)
		start := int(e.cfg.Rank) * segmentBytes
		data := append([]byte(nil), reduced[start:start+segmentBytes]...)
		return &Tensor{
			Data:  data,
			DType: tensor.DType,
			Shape: []int64{int64(segmentBytes) / int64(elementSize)},
		}, nil
	})
}

// Reduce menjumlahkan tensor semua rank dan hanya mengirim hasilnya ke root.
// Rank non-root menerima nil sebagai hasil.
func (e *NetworkCollectiveEngine) Reduce(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if root >= e.cfg.WorldSize {
		return nil, fmt.Errorf("%w: root %d must be less than world size %d", errs.ErrInvalidDistributedID, root, e.cfg.WorldSize)
	}
	if err := e.validateTensor(tensor); err != nil {
		return nil, err
	}
	if _, _, err := e.requireReducible(tensor); err != nil {
		return nil, err
	}
	isRoot := e.cfg.Rank == root
	return e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		if isRoot {
			byRank, err := e.collect(opCtx, seq, CollectiveTypeReduce, e.peerRanks)
			if err != nil {
				return nil, err
			}
			reduced, err := reduceCollectiveData(e.cfg.Rank, e.cfg.WorldSize, tensor.DType, tensor, byRank)
			if err != nil {
				return nil, err
			}
			code, _, err := collectiveDType(tensor.DType)
			if err != nil {
				return nil, err
			}
			for _, rank := range e.peerRanks {
				if err := e.sendAck(opCtx, seq, CollectiveTypeReduce, e.cfg.Workers[rank], code); err != nil {
					return nil, err
				}
			}
			return &Tensor{Data: reduced, DType: tensor.DType, Shape: append([]int64(nil), tensor.Shape...)}, nil
		}
		code, _, err := collectiveDType(tensor.DType)
		if err != nil {
			return nil, err
		}
		if err := e.sendTensor(opCtx, seq, CollectiveTypeReduce, e.cfg.Workers[root], tensor, code); err != nil {
			return nil, err
		}
		if err := e.collectAcks(opCtx, seq, CollectiveTypeReduce, []uint32{root}); err != nil {
			return nil, err
		}
		return nil, nil
	})
}

// Barrier menunggu sampai semua rank mengirim sinyal barrier untuk sequence ini.
func (e *NetworkCollectiveEngine) Barrier(ctx context.Context) error {
	if e == nil {
		return fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	_, err := e.run(ctx, func(opCtx context.Context, seq uint64) (*Tensor, error) {
		payload := encodeCollectivePayload(collectiveWireHeader{
			Op:    CollectiveTypeBarrier,
			Kind:  collectiveMessageData,
			DType: collectiveDTypeRaw,
		}, nil)
		for _, rank := range e.peerRanks {
			if err := e.transport.Send(opCtx, e.cfg.Workers[rank], e.message(seq, payload)); err != nil {
				return nil, err
			}
		}
		if _, err := e.collect(opCtx, seq, CollectiveTypeBarrier, e.peerRanks); err != nil {
			return nil, err
		}
		return nil, nil
	})
	return err
}

func (e *NetworkCollectiveEngine) exchange(ctx context.Context, seq uint64, op CollectiveType, tensor *Tensor) ([]*Tensor, error) {
	sendCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	sendErr := make(chan error, 1)
	go func() {
		sendErr <- e.sendToPeers(sendCtx, seq, op, tensor)
	}()
	byRank, err := e.collect(ctx, seq, op, e.peerRanks)
	if err != nil {
		cancel()
		<-sendErr
		return nil, err
	}
	if err := <-sendErr; err != nil {
		return nil, err
	}
	return byRank, nil
}

func collectiveElementSizeFromName(name string) (int, error) {
	code, size, err := collectiveDType(name)
	if err != nil {
		return 0, err
	}
	if code == collectiveDTypeInvalid {
		return 0, fmt.Errorf("%w: invalid collective dtype", errs.ErrInvalidArgument)
	}
	return size, nil
}

func reduceCollectiveData(rank, worldSize uint32, dtype string, local *Tensor, byRank []*Tensor) ([]byte, error) {
	if err := validatePeerTensors(rank, worldSize, dtype, len(local.Data), byRank); err != nil {
		return nil, err
	}
	switch dtype {
	case "float32":
		reduced := make([]float32, len(local.Data)/4)
		for peer := uint32(0); peer < worldSize; peer++ {
			data := local.Data
			if peer != rank {
				data = byRank[peer].Data
			}
			for i := range reduced {
				reduced[i] += math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
			}
		}
		out := make([]byte, len(reduced)*4)
		for i, value := range reduced {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(value))
		}
		return out, nil
	case "float64":
		reduced := make([]float64, len(local.Data)/8)
		for peer := uint32(0); peer < worldSize; peer++ {
			data := local.Data
			if peer != rank {
				data = byRank[peer].Data
			}
			for i := range reduced {
				reduced[i] += math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:]))
			}
		}
		out := make([]byte, len(reduced)*8)
		for i, value := range reduced {
			binary.LittleEndian.PutUint64(out[i*8:], math.Float64bits(value))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: dtype %q is not supported for reduction", errs.ErrInvalidArgument, dtype)
	}
}

func validatePeerTensors(rank, worldSize uint32, dtype string, size int, byRank []*Tensor) error {
	if uint64(len(byRank)) != uint64(worldSize) {
		return fmt.Errorf("%w: got %d peer tensors for world size %d", errs.ErrInvalidDistributedID, len(byRank), worldSize)
	}
	for peer := uint32(0); peer < worldSize; peer++ {
		if peer == rank {
			continue
		}
		tensor := byRank[peer]
		if tensor == nil {
			return fmt.Errorf("%w: missing tensor from rank %d", errs.ErrInvalidState, peer)
		}
		if tensor.DType != dtype {
			return fmt.Errorf("%w: rank %d dtype %q, want %q", errs.ErrInvalidSerialization, peer, tensor.DType, dtype)
		}
		if len(tensor.Data) != size {
			return fmt.Errorf("%w: rank %d sent %d bytes, want %d", errs.ErrInvalidSerialization, peer, len(tensor.Data), size)
		}
	}
	return nil
}

func (e *NetworkCollectiveEngine) gatherCollectiveData(local *Tensor, byRank []*Tensor, elementSize int) (*Tensor, error) {
	worldSize := e.cfg.WorldSize
	if err := validatePeerTensors(e.cfg.Rank, worldSize, local.DType, len(local.Data), byRank); err != nil {
		return nil, err
	}
	total := int64(len(local.Data)) * int64(worldSize)
	if total > e.cfg.Limits.MaxTensorBytes {
		return nil, &ResourceLimitError{Limit: "tensor_bytes", Actual: total, Allowed: e.cfg.Limits.MaxTensorBytes}
	}
	elements := total / int64(elementSize)
	if elements > e.cfg.Limits.MaxTensorElements {
		return nil, &ResourceLimitError{Limit: "tensor_elements", Actual: elements, Allowed: e.cfg.Limits.MaxTensorElements}
	}
	maxInt := int64(^uint(0) >> 1)
	if total > maxInt {
		return nil, &ResourceLimitError{Limit: "gather_bytes", Actual: total, Allowed: maxInt}
	}
	out := make([]byte, 0, int(total))
	for peer := uint32(0); peer < worldSize; peer++ {
		data := local.Data
		if peer != e.cfg.Rank {
			data = byRank[peer].Data
		}
		out = append(out, data...)
	}
	return &Tensor{Data: out, DType: local.DType, Shape: []int64{elements}}, nil
}
