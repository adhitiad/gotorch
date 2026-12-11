package generation

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TrySet seperti Set tetapi memvalidasi batas layer, rank tensor, dan
// kapasitas sequence sebelum menyimpan. Pada error pemanggil tetap
// memegang kepemilikan key/value.
func (c *KVCache) TrySet(layer int, key, value *tensor.Tensor) error {
	if c == nil {
		return fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if c.blockAlloc != nil {
		return c.trySetBlockMode(layer, key, value)
	}
	if layer < 0 || layer >= len(c.layers) {
		return fmt.Errorf("%w: cache layer %d out of range [0,%d)", errs.ErrInvalidArgument, layer, len(c.layers))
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
	// Hanya panjang sequence yang wajib sama antara K dan V di mode
	// legacy: bentuk trailing K/V boleh berbeda faktorisasi (concat
	// per-tensor divalidasi checkConcatCompatible), tetapi SliceRange
	// mengasumsikan sequence K/V sama panjang.
	valueSeq, err := sequenceLengthOf(value)
	if err != nil {
		return err
	}
	if valueSeq != seqLen {
		return fmt.Errorf("%w: cache layer %d key length %d differs from value length %d", errs.ErrInvalidShape, layer, seqLen, valueSeq)
	}
	var newRes *memory.Reservation
	if c.budget != nil {
		bytes, err := pairBytes(key, value)
		if err != nil {
			return err
		}
		res, err := c.reserveEntryBytes(bytes)
		if err != nil {
			return err
		}
		newRes = res
	}
	if c.layers[layer] == nil {
		c.layers[layer] = &KVCacheEntry{}
	}
	if c.layers[layer].Key != nil {
		_ = c.layers[layer].Key.Close()
	}
	if c.layers[layer].Value != nil {
		_ = c.layers[layer].Value.Close()
	}
	c.releaseLayerBudget(layer)
	c.layers[layer].Key = key
	c.layers[layer].Value = value
	if newRes != nil {
		c.budgets[layer] = newRes
	}
	return nil
}

// Append menambahkan key/value baru ke ujung sequence layer tertentu
// dengan penggabungan (concatenation) di sepanjang dimensi sequence.
// Kepemilikan tensor yang diteruskan berpindah ke cache pada sukses
// (tensor lama ditutup setelah penggabungan berhasil); pada error
// pemanggil tetap memegang kepemilikannya. Hanya dtype float32/float64
// kontinu yang didukung.
func (c *KVCache) Append(layer int, key, value *tensor.Tensor) error {
	if c == nil {
		return fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if c.blockAlloc != nil {
		return c.appendBlockMode(layer, key, value)
	}
	if layer < 0 || layer >= len(c.layers) {
		return fmt.Errorf("%w: cache layer %d out of range [0,%d)", errs.ErrInvalidArgument, layer, len(c.layers))
	}
	if key == nil || value == nil {
		return fmt.Errorf("%w: cache key/value must not be nil", errs.ErrInvalidArgument)
	}
	keySeq, err := sequenceLengthOf(key)
	if err != nil {
		return err
	}
	valueSeq, err := sequenceLengthOf(value)
	if err != nil {
		return err
	}
	if valueSeq != keySeq {
		return fmt.Errorf("%w: cache layer %d key length %d differs from value length %d", errs.ErrInvalidShape, layer, keySeq, valueSeq)
	}
	entry := c.layers[layer]
	if entry == nil || entry.Key == nil {
		seqLen, err := sequenceLengthOf(key)
		if err != nil {
			return err
		}
		if c.maxSeqLen > 0 && seqLen > c.maxSeqLen {
			return fmt.Errorf("%w: sequence length %d exceeds cache capacity %d", errs.ErrInvalidArgument, seqLen, c.maxSeqLen)
		}
		if _, err := sequenceLengthOf(value); err != nil {
			return err
		}
		var newRes *memory.Reservation
		if c.budget != nil {
			bytes, err := pairBytes(key, value)
			if err != nil {
				return err
			}
			res, err := c.reserveEntryBytes(bytes)
			if err != nil {
				return err
			}
			newRes = res
		}
		if c.layers[layer] == nil {
			c.layers[layer] = &KVCacheEntry{}
		}
		c.layers[layer].Key = key
		c.layers[layer].Value = value
		if newRes != nil {
			c.budgets[layer] = newRes
		}
		return nil
	}
	currentLen, err := sequenceLengthOf(entry.Key)
	if err != nil {
		return err
	}
	newLen, err := sequenceLengthOf(key)
	if err != nil {
		return err
	}
	if c.maxSeqLen > 0 && currentLen+newLen > c.maxSeqLen {
		return fmt.Errorf("%w: append would grow sequence to %d, exceeding cache capacity %d", errs.ErrInvalidArgument, currentLen+newLen, c.maxSeqLen)
	}
	var newRes *memory.Reservation
	if c.budget != nil {
		kdt, kdims, kseqA, kseqB, kblock, err := checkConcatCompatible(entry.Key, key)
		if err != nil {
			return err
		}
		kb, err := mergedPairBytes(entry.Key, key, kdt, kdims, kseqA, kseqB, kblock)
		if err != nil {
			return err
		}
		vdt, vdims, vseqA, vseqB, vblock, err := checkConcatCompatible(entry.Value, value)
		if err != nil {
			return err
		}
		vb, err := mergedPairBytes(entry.Value, value, vdt, vdims, vseqA, vseqB, vblock)
		if err != nil {
			return err
		}
		const maxInt64 = int64(^uint64(0) >> 1)
		if kb > maxInt64-vb {
			return fmt.Errorf("%w: cache merged entry byte size overflow", errs.ErrShapeOverflow)
		}
		res, err := c.reserveEntryBytes(kb + vb)
		if err != nil {
			return err
		}
		newRes = res
	}
	mergedKey, err := concatSequence(entry.Key, key)
	if err != nil {
		if newRes != nil {
			_ = newRes.Release()
		}
		return err
	}
	mergedValue, err := concatSequence(entry.Value, value)
	if err != nil {
		_ = mergedKey.Close()
		if newRes != nil {
			_ = newRes.Release()
		}
		return err
	}
	_ = entry.Key.Close()
	_ = entry.Value.Close()
	_ = key.Close()
	_ = value.Close()
	c.releaseLayerBudget(layer)
	entry.Key = mergedKey
	entry.Value = mergedValue
	if newRes != nil {
		c.budgets[layer] = newRes
	}
	return nil
}

// SliceRange mengembalikan salinan entry layer yang diiris sepanjang
// dimensi sequence pada [start, end). Tensor hasil adalah milik pemanggil
// dan harus ditutup.
func (c *KVCache) SliceRange(layer int, start, end int64) (*KVCacheEntry, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if c.blockAlloc != nil {
		return c.sliceRangeBlockMode(layer, start, end)
	}
	entry := c.Get(layer)
	if entry == nil || entry.Key == nil || entry.Value == nil {
		return nil, fmt.Errorf("%w: cache layer %d is empty", errs.ErrInvalidArgument, layer)
	}
	total, err := sequenceLengthOf(entry.Key)
	if err != nil {
		return nil, err
	}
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

// EvictOldest membuang n token tertua dari depan setiap layer yang terisi
// dan menaikkan PositionOffset sebesar n. Operasi bersifat atomik: bila satu
// layer gagal divalidasi atau diiris, cache tidak berubah. Layer yang seluruh
// sequence-nya dibuang menjadi kosong. Pemanggil harus memastikan ForwardFn
// memakai PositionOffset untuk posisi absolut.
func (c *KVCache) EvictOldest(n int64) error {
	if c == nil {
		return fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if n < 0 {
		return fmt.Errorf("%w: eviction count %d must not be negative", errs.ErrInvalidArgument, n)
	}
	if n == 0 {
		return nil
	}
	if c.blockAlloc != nil {
		return c.evictBlockMode(n)
	}
	type pendingEviction struct {
		layer    int
		entry    *KVCacheEntry
		oldBytes int64
		newBytes int64
	}
	pending := make([]pendingEviction, 0, len(c.layers))
	closePending := func() {
		for _, p := range pending {
			if p.entry != nil {
				_ = p.entry.Key.Close()
				_ = p.entry.Value.Close()
			}
		}
	}
	for i, entry := range c.layers {
		if entry == nil || entry.Key == nil {
			continue
		}
		if entry.Value == nil {
			closePending()
			return fmt.Errorf("%w: cache layer %d has a key without a value", errs.ErrInvalidShape, i)
		}
		seqLen, err := sequenceLengthOf(entry.Key)
		if err != nil {
			closePending()
			return err
		}
		valueLen, err := sequenceLengthOf(entry.Value)
		if err != nil {
			closePending()
			return err
		}
		if valueLen != seqLen {
			closePending()
			return fmt.Errorf("%w: cache layer %d key length %d differs from value length %d", errs.ErrInvalidShape, i, seqLen, valueLen)
		}
		if n > seqLen {
			closePending()
			return fmt.Errorf("%w: cannot evict %d tokens from layer %d with sequence length %d", errs.ErrInvalidArgument, n, i, seqLen)
		}
		var oldBytes int64
		if c.budget != nil {
			b, err := pairBytes(entry.Key, entry.Value)
			if err != nil {
				closePending()
				return err
			}
			oldBytes = b
		}
		if n == seqLen {
			pending = append(pending, pendingEviction{layer: i, oldBytes: oldBytes})
			continue
		}
		keySlice, err := sliceSequence(entry.Key, n, seqLen)
		if err != nil {
			closePending()
			return err
		}
		valueSlice, err := sliceSequence(entry.Value, n, seqLen)
		if err != nil {
			_ = keySlice.Close()
			closePending()
			return err
		}
		var newBytes int64
		if c.budget != nil {
			b, err := pairBytes(keySlice, valueSlice)
			if err != nil {
				_ = keySlice.Close()
				_ = valueSlice.Close()
				closePending()
				return err
			}
			newBytes = b
		}
		pending = append(pending, pendingEviction{layer: i, entry: &KVCacheEntry{Key: keySlice, Value: valueSlice}, oldBytes: oldBytes, newBytes: newBytes})
	}
	if len(pending) == 0 {
		return fmt.Errorf("%w: cache is empty", errs.ErrInvalidArgument)
	}
	for _, p := range pending {
		old := c.layers[p.layer]
		if old != nil {
			if old.Key != nil {
				_ = old.Key.Close()
			}
			if old.Value != nil {
				_ = old.Value.Close()
			}
		}
		c.layers[p.layer] = p.entry
		if c.budget != nil && p.layer < len(c.budgets) && c.budgets[p.layer] != nil {
			if p.entry == nil {
				c.releaseLayerBudget(p.layer)
			} else if delta := p.oldBytes - p.newBytes; delta > 0 {
				_ = c.budgets[p.layer].Shrink(delta)
			}
		}
	}
	c.offset += n
	return nil
}

// Close menutup semua tensor dalam cache. Close berulang aman.
func (c *KVCache) Close() error {
	if c == nil {
		return nil
	}
	if c.blockAlloc != nil {
		c.resetBlockMode()
		return nil
	}
	var firstErr error
	for i := range c.layers {
		if c.layers[i] != nil {
			if c.layers[i].Key != nil {
				if err := c.layers[i].Key.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
			}
			if c.layers[i].Value != nil {
				if err := c.layers[i].Value.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
			}
		}
	}
	for i := range c.budgets {
		c.releaseLayerBudget(i)
	}
	return firstErr
}
