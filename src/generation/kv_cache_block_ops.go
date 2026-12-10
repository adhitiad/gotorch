package generation

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// blocksForTensor membagi satu tensor kontinu menjadi blok-blok allocator
// berukuran blockTokens. Transaksional: pada error semua blok yang sudah
// diperoleh dilepas dan tidak ada yang terpasang.
func blocksForTensor(ctx context.Context, alloc *KVBlockAllocator, t *tensor.Tensor, blockTokens int64) ([]*TensorBlock, error) {
	seqLen, err := sequenceLengthOf(t)
	if err != nil {
		return nil, err
	}
	if seqLen <= 0 {
		return nil, fmt.Errorf("%w: cannot blockify tensor with sequence length %d", errs.ErrInvalidShape, seqLen)
	}
	var blocks []*TensorBlock
	releaseAll := func() {
		for _, b := range blocks {
			_ = b.Release()
		}
	}
	for start := int64(0); start < seqLen; start += blockTokens {
		end := start + blockTokens
		if end > seqLen {
			end = seqLen
		}
		chunk, err := sliceSequence(t, start, end)
		if err != nil {
			releaseAll()
			return nil, err
		}
		values, elementType, dims, err := readFlatValues(chunk)
		_ = chunk.Close()
		if err != nil {
			releaseAll()
			return nil, err
		}
		block, err := acquireFilledBlock(ctx, alloc, elementType, dims, values)
		if err != nil {
			releaseAll()
			return nil, err
		}
		blocks = append(blocks, block)
	}
	return blocks, nil
}

// concatBlockTensors mematerialisasi salinan kontinu dari daftar blok.
// Tensor hasil milik pemanggil.
func concatBlockTensors(blocks []*TensorBlock) (*tensor.Tensor, error) {
	if len(blocks) == 0 {
		return nil, nil
	}
	values, elementType, dims, err := readFlatValues(blocks[0].Tensor())
	if err != nil {
		return nil, err
	}
	acc, err := writeFlatValues(elementType, dims, values)
	if err != nil {
		return nil, err
	}
	for _, block := range blocks[1:] {
		merged, err := concatSequence(acc, block.Tensor())
		_ = acc.Close()
		if err != nil {
			return nil, err
		}
		acc = merged
	}
	return acc, nil
}

func releaseTensorBlocks(blocks []*TensorBlock) {
	for _, b := range blocks {
		_ = b.Release()
	}
}

// retainTensorBlocks menaikkan refcount seluruh blok; pada kegagalan semua
// Retain yang sudah berhasil dikembalikan (atomik dari sisi pemanggil).
func retainTensorBlocks(blocks []*TensorBlock) error {
	for i, b := range blocks {
		if err := b.Retain(); err != nil {
			for _, prev := range blocks[:i] {
				_ = prev.Release()
			}
			return err
		}
	}
	return nil
}

// cloneBlockLayers menyalin struktur layer blok dengan lease berbagi
// (retain), bukan salinan data.
func cloneBlockLayers(src []*kvBlockLayer) ([]*kvBlockLayer, error) {
	if src == nil {
		return nil, nil
	}
	out := make([]*kvBlockLayer, len(src))
	for i, layer := range src {
		if layer == nil {
			continue
		}
		clone := &kvBlockLayer{seqLen: layer.seqLen}
		if err := retainTensorBlocks(layer.keys); err != nil {
			releaseBlockLayers(out[:i])
			return nil, err
		}
		clone.keys = append(clone.keys, layer.keys...)
		if err := retainTensorBlocks(layer.values); err != nil {
			releaseTensorBlocks(clone.keys)
			releaseBlockLayers(out[:i])
			return nil, err
		}
		clone.values = append(clone.values, layer.values...)
		out[i] = clone
	}
	return out, nil
}

func releaseBlockLayers(layers []*kvBlockLayer) {
	for _, layer := range layers {
		if layer == nil {
			continue
		}
		releaseTensorBlocks(layer.keys)
		releaseTensorBlocks(layer.values)
	}
}

// getBlockMode mematerialisasi entry kontinu dari blok layer. Berbeda
// dengan mode legacy (entry internal), tensor yang dikembalikan adalah
// salinan milik pemanggil dan wajib ditutup pemanggil.
func (c *KVCache) getBlockMode(layer int) *KVCacheEntry {
	if c == nil || layer < 0 || layer >= len(c.blockLayers) || c.blockLayers[layer] == nil {
		return nil
	}
	layerBlocks := c.blockLayers[layer]
	if layerBlocks.seqLen == 0 {
		return nil
	}
	keyCopy, err := concatBlockTensors(layerBlocks.keys)
	if err != nil {
		return nil
	}
	valueCopy, err := concatBlockTensors(layerBlocks.values)
	if err != nil {
		_ = keyCopy.Close()
		return nil
	}
	return &KVCacheEntry{Key: keyCopy, Value: valueCopy}
}

func acquireFromTensor(ctx context.Context, alloc *KVBlockAllocator, t *tensor.Tensor) (*TensorBlock, error) {
	values, elementType, dims, err := readFlatValues(t)
	if err != nil {
		return nil, err
	}
	return acquireFilledBlock(ctx, alloc, elementType, dims, values)
}

func acquireFromTensorSlice(ctx context.Context, alloc *KVBlockAllocator, t *tensor.Tensor, start, end int64) (*TensorBlock, error) {
	sliced, err := sliceSequence(t, start, end)
	if err != nil {
		return nil, err
	}
	defer sliced.Close()
	return acquireFromTensor(ctx, alloc, sliced)
}

func (c *KVCache) sliceRangeBlockMode(layer int, start, end int64) (*KVCacheEntry, error) {
	entry := c.getBlockMode(layer)
	if entry == nil {
		return nil, fmt.Errorf("%w: cache layer %d is empty", errs.ErrInvalidArgument, layer)
	}
	defer func() {
		_ = entry.Key.Close()
		_ = entry.Value.Close()
	}()
	total := c.blockLayers[layer].seqLen
	if start < 0 || end < start || end > total {
		return nil, fmt.Errorf("%w: slice [%d,%d) out of sequence length %d", errs.ErrInvalidShape, start, end, total)
	}
	keySlice, err := sliceSequence(entry.Key, start, end)
	if err != nil {
		return nil, err
	}
	valueSlice, err := sliceSequence(entry.Value, start, end)
	if err != nil {
		_ = keySlice.Close()
		return nil, err
	}
	return &KVCacheEntry{Key: keySlice, Value: valueSlice}, nil
}

func (c *KVCache) resetBlockMode() {
	for i, layer := range c.blockLayers {
		if layer != nil {
			releaseTensorBlocks(layer.keys)
			releaseTensorBlocks(layer.values)
		}
		c.blockLayers[i] = nil
	}
	c.offset = 0
}

func (c *KVCache) evictBlockMode(n int64) error {
	type pendingLayer struct {
		index    int
		prepared *kvBlockLayer
		dropped  []*TensorBlock
	}
	var pendings []pendingLayer
	var acquired []*TensorBlock
	cleanup := func() {
		releaseTensorBlocks(acquired)
	}
	ctx := context.Background()
	anyFilled := false
	for i, layer := range c.blockLayers {
		if layer == nil || layer.seqLen == 0 {
			continue
		}
		anyFilled = true
		if n > layer.seqLen {
			cleanup()
			return fmt.Errorf("%w: cannot evict %d tokens from layer %d with sequence length %d", errs.ErrInvalidArgument, n, i, layer.seqLen)
		}
		prepared := &kvBlockLayer{seqLen: layer.seqLen - n}
		var dropped []*TensorBlock
		dropLeft := n
		idx := 0
		for idx < len(layer.keys) && dropLeft >= blockSeqLen(layer.keys[idx]) {
			dropLeft -= blockSeqLen(layer.keys[idx])
			dropped = append(dropped, layer.keys[idx], layer.values[idx])
			idx++
		}
		if dropLeft > 0 {
			seq := blockSeqLen(layer.keys[idx])
			trimmedKey, err := acquireFromTensorSlice(ctx, c.blockAlloc, layer.keys[idx].Tensor(), dropLeft, seq)
			if err != nil {
				cleanup()
				return err
			}
			acquired = append(acquired, trimmedKey)
			trimmedValue, err := acquireFromTensorSlice(ctx, c.blockAlloc, layer.values[idx].Tensor(), dropLeft, seq)
			if err != nil {
				cleanup()
				return err
			}
			acquired = append(acquired, trimmedValue)
			dropped = append(dropped, layer.keys[idx], layer.values[idx])
			prepared.keys = append(prepared.keys, trimmedKey)
			prepared.values = append(prepared.values, trimmedValue)
			idx++
		}
		prepared.keys = append(prepared.keys, layer.keys[idx:]...)
		prepared.values = append(prepared.values, layer.values[idx:]...)
		pendings = append(pendings, pendingLayer{index: i, prepared: prepared, dropped: dropped})
	}
	if !anyFilled {
		return fmt.Errorf("%w: cache is empty", errs.ErrInvalidArgument)
	}
	for _, p := range pendings {
		if p.prepared.seqLen == 0 {
			p.prepared.keys = nil
			p.prepared.values = nil
			c.blockLayers[p.index] = nil
		} else {
			c.blockLayers[p.index] = p.prepared
		}
		releaseTensorBlocks(p.dropped)
	}
	c.offset += n
	return nil
}
