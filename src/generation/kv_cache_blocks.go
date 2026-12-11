package generation

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// kvBlockLayer adalah storage per-layer dalam mode blok (T30.2): daftar
// TensorBlock lepas [batch, tokensInBlock, ...trailing]. Semua blok kecuali
// terakhir terisi penuh sejumlah BlockTokens allocator; blok terakhir
// boleh parsial. Blok tidak pernah dimutasi setelah terpasang — append
// menulis ulang blok ekor secara utuh (copy-on-write per blok) sehingga
// snapshot yang berbagi lease (prefix cache) tidak pernah terkorupsi.
type kvBlockLayer struct {
	keys   []*TensorBlock
	values []*TensorBlock
	seqLen int64
}

// NewKVCacheWithBlockAllocator membuat KVCache dengan storage blok tensor
// yang dipinjam dari alloc. Kapasitas policy tetap ditegakkan secara
// logis sebelum ForwardFn/append apa pun; bound fisik (MaxBlocks dan
// budget) ditegakkan allocator sebelum setiap blok dialokasikan.
// Policy.Budget tidak boleh diisi bersamaan (budget adalah milik
// allocator); budget dengan policy queue ditolak karena Append tidak
// memiliki context pemanggil untuk menunggu.
func NewKVCacheWithBlockAllocator(numLayers int, policy CachePolicy, alloc *KVBlockAllocator) (*KVCache, error) {
	if numLayers < 0 {
		return nil, fmt.Errorf("%w: KV cache layer count must be non-negative, got %d", errs.ErrInvalidArgument, numLayers)
	}
	if alloc == nil {
		return nil, fmt.Errorf("%w: KV block allocator is required", errs.ErrInvalidArgument)
	}
	if policy.Budget != nil {
		return nil, fmt.Errorf("%w: CachePolicy.Budget cannot be combined with a block allocator (configure the budget on the allocator)", errs.ErrInvalidArgument)
	}
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	policy = policy.normalized()
	policy.Budget = nil
	if alloc.budget != nil && alloc.budget.Stats().Policy == memory.PressureQueue {
		return nil, fmt.Errorf("%w: block-mode KV cache requires a non-queue memory budget policy", errs.ErrInvalidArgument)
	}
	cache := &KVCache{
		layers:      make([]*KVCacheEntry, numLayers),
		budgets:     make([]*memory.Reservation, numLayers),
		maxSeqLen:   policy.Capacity,
		policy:      policy,
		blockAlloc:  alloc,
		blockLayers: make([]*kvBlockLayer, numLayers),
	}
	return cache, nil
}

// UsesBlockAllocator melaporkan apakah cache ini memakai storage blok
// tensor dari KVBlockAllocator (mode T30.2) alih-alih tensor kontinu.
func (c *KVCache) UsesBlockAllocator() bool {
	return c != nil && c.blockAlloc != nil
}

func (c *KVCache) blockLenAt(layer int) int64 {
	if c == nil || layer < 0 || layer >= len(c.blockLayers) || c.blockLayers[layer] == nil {
		return 0
	}
	return c.blockLayers[layer].seqLen
}

func blockSeqLen(b *TensorBlock) int64 {
	if b == nil || b.Tensor() == nil {
		return 0
	}
	n, err := sequenceLengthOf(b.Tensor())
	if err != nil {
		return 0
	}
	return n
}

// acquireFilledBlock meminjam blok bermuatan penuh: acquire dari pool/budget
// dulu, baru tulis nilai ke tensor pinjamannya.
func acquireFilledBlock(ctx context.Context, alloc *KVBlockAllocator, elementType dtype.DType, dims []int64, values []float64) (*TensorBlock, error) {
	block, err := alloc.AcquireTensorBlock(ctx, elementType, dims)
	if err != nil {
		return nil, err
	}
	if err := writeFlatInto(block.Tensor(), elementType, values); err != nil {
		_ = block.Release()
		return nil, err
	}
	return block, nil
}

func writeFlatInto(t *tensor.Tensor, elementType dtype.DType, values []float64) error {
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		return tensor.Write(t, converted)
	}
	return tensor.Write(t, values)
}

func (c *KVCache) trySetBlockMode(layer int, key, value *tensor.Tensor) error {
	if layer < 0 || layer >= len(c.blockLayers) {
		return fmt.Errorf("%w: cache layer %d out of range [0,%d)", errs.ErrInvalidArgument, layer, len(c.blockLayers))
	}
	if key == nil || value == nil {
		return fmt.Errorf("%w: cache key/value must not be nil", errs.ErrInvalidArgument)
	}
	seqLen, err := sequenceLengthOf(key)
	if err != nil {
		return err
	}
	if c.maxSeqLen > 0 && seqLen > c.maxSeqLen {
		return fmt.Errorf("%w: sequence length %d exceeds cache capacity %d", errs.ErrInvalidArgument, seqLen, c.maxSeqLen)
	}
	valueSeq, err := sequenceLengthOf(value)
	if err != nil {
		return err
	}
	if valueSeq != seqLen {
		return fmt.Errorf("%w: cache layer %d key length %d differs from value length %d", errs.ErrInvalidShape, layer, seqLen, valueSeq)
	}
	ctx := context.Background()
	keyBlocks, err := blocksForTensor(ctx, c.blockAlloc, key, c.blockAlloc.cfg.BlockTokens)
	if err != nil {
		return err
	}
	valueBlocks, err := blocksForTensor(ctx, c.blockAlloc, value, c.blockAlloc.cfg.BlockTokens)
	if err != nil {
		releaseTensorBlocks(keyBlocks)
		return err
	}
	old := c.blockLayers[layer]
	c.blockLayers[layer] = &kvBlockLayer{keys: keyBlocks, values: valueBlocks, seqLen: seqLen}
	if old != nil {
		releaseTensorBlocks(old.keys)
		releaseTensorBlocks(old.values)
	}
	// Kontrak kepemilikan sama seperti TrySet legacy: sukses berarti
	// kepemilikan tensor sumber berpindah ke cache (mode blok menyalin
	// nilainya ke blok, lalu menutup sumber).
	_ = key.Close()
	_ = value.Close()
	return nil
}

func (c *KVCache) appendBlockMode(layer int, key, value *tensor.Tensor) error {
	if layer < 0 || layer >= len(c.blockLayers) {
		return fmt.Errorf("%w: cache layer %d out of range [0,%d)", errs.ErrInvalidArgument, layer, len(c.blockLayers))
	}
	if key == nil || value == nil {
		return fmt.Errorf("%w: cache key/value must not be nil", errs.ErrInvalidArgument)
	}
	newSeq, err := sequenceLengthOf(key)
	if err != nil {
		return err
	}
	valueSeq, err := sequenceLengthOf(value)
	if err != nil {
		return err
	}
	if valueSeq != newSeq {
		return fmt.Errorf("%w: cache layer %d key length %d differs from value length %d", errs.ErrInvalidShape, layer, newSeq, valueSeq)
	}
	current := c.blockLayers[layer]
	var currentLen int64
	if current != nil {
		currentLen = current.seqLen
	}
	if c.maxSeqLen > 0 && currentLen+newSeq > c.maxSeqLen {
		return fmt.Errorf("%w: append would grow sequence to %d, exceeding cache capacity %d", errs.ErrInvalidArgument, currentLen+newSeq, c.maxSeqLen)
	}
	// Kompatibilitas bentuk terhadap blok yang ada (atau key/value satu sama lain).
	if currentLen > 0 {
		if _, _, _, _, _, err := checkConcatCompatible(current.keys[0].Tensor(), key); err != nil {
			return err
		}
		if _, _, _, _, _, err := checkConcatCompatible(current.values[0].Tensor(), value); err != nil {
			return err
		}
	} else {
		if err := checkKeyValuePair(key, value); err != nil {
			return err
		}
	}

	ctx := context.Background()
	blockTokens := c.blockAlloc.cfg.BlockTokens
	var acquiredKeys, acquiredValues []*TensorBlock
	fail := func(err error) error {
		releaseTensorBlocks(acquiredKeys)
		releaseTensorBlocks(acquiredValues)
		return err
	}
	offset := int64(0)
	var tailKey, tailValue *TensorBlock
	if currentLen > 0 {
		tailIndex := len(current.keys) - 1
		tailSeq := blockSeqLen(current.keys[tailIndex])
		if tailSeq < blockTokens {
			fill := blockTokens - tailSeq
			if fill > newSeq {
				fill = newSeq
			}
			tailKey, err = mergedTailBlock(ctx, c.blockAlloc, current.keys[tailIndex].Tensor(), key, fill)
			if err != nil {
				return fail(err)
			}
			tailValue, err = mergedTailBlock(ctx, c.blockAlloc, current.values[tailIndex].Tensor(), value, fill)
			if err != nil {
				_ = tailKey.Release()
				return fail(err)
			}
			acquiredKeys = append(acquiredKeys, tailKey)
			acquiredValues = append(acquiredValues, tailValue)
			offset += fill
		}
	}
	for offset < newSeq {
		end := offset + blockTokens
		if end > newSeq {
			end = newSeq
		}
		chunkKey, err := acquireFromTensorSlice(ctx, c.blockAlloc, key, offset, end)
		if err != nil {
			return fail(err)
		}
		chunkValue, err := acquireFromTensorSlice(ctx, c.blockAlloc, value, offset, end)
		if err != nil {
			_ = chunkKey.Release()
			return fail(err)
		}
		acquiredKeys = append(acquiredKeys, chunkKey)
		acquiredValues = append(acquiredValues, chunkValue)
		offset = end
	}

	// Commit: semua blok baru sudah terisi; cache lama utuh sampai titik ini.
	if current == nil {
		current = &kvBlockLayer{}
		c.blockLayers[layer] = current
	}
	if tailKey != nil {
		tailIndex := len(current.keys) - 1
		oldTailKey, oldTailValue := current.keys[tailIndex], current.values[tailIndex]
		current.keys[tailIndex] = tailKey
		current.values[tailIndex] = tailValue
		_ = oldTailKey.Release()
		_ = oldTailValue.Release()
		restKeys := acquiredKeys[1:]
		restValues := acquiredValues[1:]
		current.keys = append(current.keys, restKeys...)
		current.values = append(current.values, restValues...)
	} else {
		current.keys = append(current.keys, acquiredKeys...)
		current.values = append(current.values, acquiredValues...)
	}
	current.seqLen += newSeq
	// Kontrak kepemilikan sama seperti Append legacy: sukses berarti
	// kepemilikan tensor sumber berpindah ke cache.
	_ = key.Close()
	_ = value.Close()
	return nil
}

// mergedTailBlock menggabungkan blok ekor yang ada dengan fill token
// pertama dari src, lalu menyalin hasilnya ke blok allocator baru. Blok
// ekor lama tidak dimutasi (aman untuk lease yang dishare).
func mergedTailBlock(ctx context.Context, alloc *KVBlockAllocator, tail, src *tensor.Tensor, fill int64) (*TensorBlock, error) {
	addition, err := sliceSequence(src, 0, fill)
	if err != nil {
		return nil, err
	}
	defer addition.Close()
	merged, err := concatSequence(tail, addition)
	if err != nil {
		return nil, err
	}
	defer merged.Close()
	return acquireFromTensor(ctx, alloc, merged)
}

// checkKeyValuePair memvalidasi key/value pasangan: dtype sama dan bentuk
// sama persis selain dimensi sequence (dim 1).
func checkKeyValuePair(key, value *tensor.Tensor) error {
	keyMeta, err := key.Metadata()
	if err != nil {
		return err
	}
	valueMeta, err := value.Metadata()
	if err != nil {
		return err
	}
	if keyMeta.DType() != valueMeta.DType() {
		return fmt.Errorf("%w: cache key dtype %v and value dtype %v differ", errs.ErrInvalidShape, keyMeta.DType(), valueMeta.DType())
	}
	kd, vd := keyMeta.Shape().Dims(), valueMeta.Shape().Dims()
	if len(kd) != len(vd) {
		return fmt.Errorf("%w: cache key shape %v and value shape %v differ", errs.ErrInvalidShape, kd, vd)
	}
	for dim := range kd {
		if dim != 1 && kd[dim] != vd[dim] {
			return fmt.Errorf("%w: cache key shape %v and value shape %v differ", errs.ErrInvalidShape, kd, vd)
		}
	}
	return nil
}

// acquireFromTensor menyerahkan salinan nilai tensor sumber ke blok baru.
