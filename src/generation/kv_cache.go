// Package generation menyediakan autoregressive generation dengan KV cache,
// berbagai strategi sampling, dan pembatalan konteks.
package generation

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// KVCacheEntry menyimpan key dan value untuk satu layer pada satu posisi.
type KVCacheEntry struct {
	Key   *tensor.Tensor
	Value *tensor.Tensor
}

// KVCache menyimpan state key-value untuk inferensi autoregressive.
//
// Kontrak layout: tensor yang disimpan memiliki layout
// [batch, sequence, ...] — dimensi ke-1 adalah sequence length, sesuai
// yang diasumsikan Len/LenAt/Append. ForwardFn pemanggil bertanggung
// jawab atas layout ini.
//
// Kepemilikan: Set/TrySet/Append mengambil alih tensor yang diberikan
// (tensor lama pada layer yang sama ditutup). Pada Append yang gagal,
// pemanggil tetap memegang kepemilikan tensor yang diteruskan.
//
// Cache dapat dibatasi sequence length per layer dengan
// NewKVCacheWithCapacity; cache adalah satu stream sequence (batch pada
// tensor adalah dimensi batch tensor, bukan multi-sequence independen).
type KVCache struct {
	layers    []*KVCacheEntry
	maxSeqLen int64 // 0 = tidak terbatas
	policy    CachePolicy
	// blockAlloc/blockLayers aktif hanya pada mode blok (T30.2, lihat
	// NewKVCacheWithBlockAllocator); mode legacy memakai layers kontinu.
	blockAlloc  *KVBlockAllocator
	blockLayers []*kvBlockLayer
	// budget, bila diisi, direservasi per layer sebesar byte tensor
	// key+value yang tersimpan; dilepas saat entry diganti/di-evict/direset/
	// ditutup. budgets paralel dengan layers (nil bila tidak ada reservasi).
	budget  *memory.Budget
	budgets []*memory.Reservation
	// offset adalah jumlah token yang sudah dibuang dari depan cache oleh
	// EvictOldest. ForwardFn yang memakai eviction wajib menambahkan offset
	// ini saat menghitung posisi absolut token baru.
	offset int64
}

// NewKVCache membuat cache kosong tak terbatas dengan jumlah layer yang
// ditentukan. Untuk batas memori eksplisit gunakan NewKVCacheWithCapacity.
func NewKVCache(numLayers int) *KVCache {
	return &KVCache{
		layers:  make([]*KVCacheEntry, numLayers),
		budgets: make([]*memory.Reservation, numLayers),
	}
}

// NewKVCacheWithCapacity membuat cache kosong yang membatasi sequence
// length setiap layer sampai maxSeqLen token dengan kebijakan
// CacheEvictionReject. Nilai maxSeqLen <= 0 sama dengan tak terbatas.
func NewKVCacheWithCapacity(numLayers int, maxSeqLen int64) *KVCache {
	cache := NewKVCache(numLayers)
	if maxSeqLen > 0 {
		cache.maxSeqLen = maxSeqLen
	}
	cache.policy = CachePolicy{Capacity: cache.maxSeqLen, Eviction: CacheEvictionReject}
	return cache
}

// NewKVCacheWithPolicy membuat cache kosong dengan kapasitas dan kebijakan
// eviction eksplisit. Policy divalidasi sebelum cache dialokasikan.
func NewKVCacheWithPolicy(numLayers int, policy CachePolicy) (*KVCache, error) {
	if policy.Budget != nil {
		stripped := policy
		stripped.Budget = nil
		return NewKVCacheWithBudget(numLayers, stripped, policy.Budget)
	}
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	policy = policy.normalized()
	cache := NewKVCache(numLayers)
	cache.maxSeqLen = policy.Capacity
	cache.policy = policy
	return cache, nil
}

// NewKVCacheWithBudget membuat cache dengan policy kapasitas token dan
// budget memori eksternal (kategori MemoryKVCache). Policy queue pada
// budget ditolak karena API KV cache tidak memiliki context pemanggil
// untuk menunggu; gunakan policy reject (atau bounded, dengan grant
// sebagian yang ditolak di sini sebagai tidak mencukupi).
func NewKVCacheWithBudget(numLayers int, policy CachePolicy, budget *memory.Budget) (*KVCache, error) {
	policy.Budget = nil // hindari delegasi rekursif dari NewKVCacheWithPolicy
	cache, err := NewKVCacheWithPolicy(numLayers, policy)
	if err != nil {
		return nil, err
	}
	if budget != nil && budget.Stats().Policy == memory.PressureQueue {
		return nil, fmt.Errorf("%w: KV cache budget requires reject or bounded policy", errs.ErrInvalidArgument)
	}
	cache.budget = budget
	if cache.budgets == nil {
		cache.budgets = make([]*memory.Reservation, numLayers)
	}
	return cache, nil
}

// BudgetStats mengembalikan snapshot budget eksternal bila cache dibuat
// dengan budget; nil bila tanpa budget.
func (c *KVCache) BudgetStats() *memory.BudgetStats {
	if c == nil || c.budget == nil {
		return nil
	}
	stats := c.budget.Stats()
	return &stats
}

func tensorBytesChecked(t *tensor.Tensor) (int64, error) {
	if t == nil {
		return 0, fmt.Errorf("%w: nil cache tensor", errs.ErrInvalidArgument)
	}
	meta, err := t.Metadata()
	if err != nil {
		return 0, err
	}
	elemSize, err := meta.DType().Size()
	if err != nil {
		return 0, err
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	numel := int64(1)
	for _, dim := range meta.Shape().Dims() {
		if dim < 0 {
			return 0, fmt.Errorf("%w: cache tensor dimension must be non-negative", errs.ErrInvalidArgument)
		}
		if dim > 0 && numel > maxInt64/dim {
			return 0, fmt.Errorf("%w: cache tensor element count overflow", errs.ErrShapeOverflow)
		}
		numel *= dim
	}
	if elemSize > 0 && numel > maxInt64/elemSize {
		return 0, fmt.Errorf("%w: cache tensor byte size overflow", errs.ErrShapeOverflow)
	}
	return numel * elemSize, nil
}

func pairBytes(key, value *tensor.Tensor) (int64, error) {
	kb, err := tensorBytesChecked(key)
	if err != nil {
		return 0, err
	}
	vb, err := tensorBytesChecked(value)
	if err != nil {
		return 0, err
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if kb > maxInt64-vb {
		return 0, fmt.Errorf("%w: cache entry byte size overflow", errs.ErrShapeOverflow)
	}
	return kb + vb, nil
}

func mergedPairBytes(a, b *tensor.Tensor, dt dtype.DType, dims []int64, seqA, seqB, block int64) (int64, error) {
	const maxInt64 = int64(^uint64(0) >> 1)
	elemSize, err := dt.Size()
	if err != nil {
		return 0, err
	}
	mergedSeq := seqA + seqB
	if mergedSeq < seqA {
		return 0, fmt.Errorf("%w: cache merged sequence overflow", errs.ErrShapeOverflow)
	}
	numel := dims[0]
	for _, factor := range []int64{mergedSeq, block} {
		if factor > 0 && numel > maxInt64/factor {
			return 0, fmt.Errorf("%w: cache merged tensor overflow", errs.ErrShapeOverflow)
		}
		numel *= factor
	}
	if elemSize > 0 && numel > maxInt64/elemSize {
		return 0, fmt.Errorf("%w: cache merged tensor byte overflow", errs.ErrShapeOverflow)
	}
	return numel * elemSize, nil
}

// reserveEntryBytes mereservasi byte satu entry pada budget cache.
// Tanpa budget, mengembalikan (nil, nil). Grant sebagian ditolak agar
// reservasi selalu menutupi seluruh entry yang tersimpan.
func (c *KVCache) reserveEntryBytes(bytes int64) (*memory.Reservation, error) {
	if c.budget == nil || bytes == 0 {
		return nil, nil
	}
	res, err := c.budget.Reserve(context.Background(), memory.MemoryKVCache, bytes)
	if err != nil {
		return nil, err
	}
	if !res.Satisfied() {
		granted, requested := res.Bytes(), res.Requested()
		_ = res.Release()
		return nil, fmt.Errorf("%w: KV cache budget grant %d of %d bytes", memory.ErrMemoryLimit, granted, requested)
	}
	return res, nil
}

func (c *KVCache) releaseLayerBudget(layer int) {
	if layer < 0 || layer >= len(c.budgets) || c.budgets[layer] == nil {
		return
	}
	_ = c.budgets[layer].Release()
	c.budgets[layer] = nil
}

// Policy mengembalikan kebijakan cache yang disimpan saat konstruksi.
func (c *KVCache) Policy() CachePolicy {
	if c == nil {
		return CachePolicy{Eviction: CacheEvictionReject}
	}
	return c.policy
}

// Capacity mengembalikan batas sequence length per layer (0 = tak terbatas).
func (c *KVCache) Capacity() int64 {
	if c == nil {
		return 0
	}
	return c.maxSeqLen
}

// PositionOffset mengembalikan jumlah token yang sudah dibuang dari depan
// cache. Nilainya nol selama EvictOldest belum pernah dipanggil atau setelah
// Reset.
func (c *KVCache) PositionOffset() int64 {
	if c == nil {
		return 0
	}
	return c.offset
}

// Layers mengembalikan jumlah layer cache.
func (c *KVCache) Layers() int {
	if c == nil {
		return 0
	}
	return len(c.layers)
}

// Len mengembalikan jumlah token yang sudah dicache per layer (layer 0).
// Tensor tanpa dimensi sequence yang dapat dikenali menghasilkan 0,
// sesuai perilaku historis cache ini.
func (c *KVCache) Len() int {
	n, err := c.LenAt(0)
	if err != nil {
		return 0
	}
	return int(n)
}

// LenAt mengembalikan sequence length cache pada satu layer. Layer tanpa
// entri menghasilkan 0 tanpa error; entri tanpa dimensi sequence yang
// valid menghasilkan error.
func (c *KVCache) LenAt(layer int) (int64, error) {
	if c != nil && c.blockAlloc != nil {
		return c.blockLenAt(layer), nil
	}
	if c == nil || layer < 0 || layer >= len(c.layers) || c.layers[layer] == nil || c.layers[layer].Key == nil {
		return 0, nil
	}
	return sequenceLengthOf(c.layers[layer].Key)
}

func sequenceLengthOf(t *tensor.Tensor) (int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return 0, err
	}
	dims := meta.Shape().Dims()
	if len(dims) < 2 {
		return 0, fmt.Errorf("%w: cache tensor rank %d, want at least 2 with sequence at dim 1", errs.ErrInvalidShape, len(dims))
	}
	return dims[1], nil
}

// Reset mengosongkan seluruh cache dan menutup tensor yang tersimpan di dalamnya.
func (c *KVCache) Reset() {
	if c == nil {
		return
	}
	if c.blockAlloc != nil {
		c.resetBlockMode()
		return
	}
	for i := range c.layers {
		c.releaseLayerBudget(i)
	}
	for i := range c.layers {
		if c.layers[i] != nil {
			if c.layers[i].Key != nil {
				_ = c.layers[i].Key.Close()
			}
			if c.layers[i].Value != nil {
				_ = c.layers[i].Value.Close()
			}
		}
		c.layers[i] = nil
	}
	c.offset = 0
}

// Get mengembalikan entry cache untuk layer tertentu. Pada mode blok
// (T30.2) entry yang dikembalikan adalah salinan materialisasi dari
// blok-bloknya dan dimiliki pemanggil (wajib ditutup); pada mode legacy
// entry internal dikembalikan apa adanya.
func (c *KVCache) Get(layer int) *KVCacheEntry {
	if c != nil && c.blockAlloc != nil {
		return c.getBlockMode(layer)
	}
	if c == nil || layer < 0 || layer >= len(c.layers) {
		return nil
	}
	return c.layers[layer]
}

// Set menyimpan key dan value untuk layer tertentu, mengambil alih
// kepemilikannya dan menutup tensor lama. Set adalah bentuk legacy
// tanpa pemeriksaan kapasitas; gunakan TrySet untuk cache terbatas.
func (c *KVCache) Set(layer int, key, value *tensor.Tensor) {
	_ = c.TrySet(layer, key, value)
}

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

func readFlatValues(t *tensor.Tensor) ([]float64, dtype.DType, []int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		out := make([]float64, len(items))
		for i, v := range items {
			out[i] = float64(v)
		}
		return out, dtype.Float32, dims, nil
	case dtype.Float64:
		items, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		return items, dtype.Float64, dims, nil
	default:
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: cache tensor dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func writeFlatValues(elementType dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		err = tensor.Write(out, converted)
	} else {
		err = tensor.Write(out, values)
	}
	if err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

func checkConcatCompatible(a, b *tensor.Tensor) (dtype.DType, []int64, int64, int64, int64, error) {
	aMeta, err := a.Metadata()
	if err != nil {
		return dtype.Invalid, nil, 0, 0, 0, err
	}
	bMeta, err := b.Metadata()
	if err != nil {
		return dtype.Invalid, nil, 0, 0, 0, err
	}
	aDims, bDims := aMeta.Shape().Dims(), bMeta.Shape().Dims()
	if len(aDims) < 2 || len(bDims) < 2 {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensors must have rank at least 2", errs.ErrInvalidShape)
	}
	if aMeta.DType() != bMeta.DType() {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensor dtypes differ (%v vs %v)", errs.ErrInvalidShape, aMeta.DType(), bMeta.DType())
	}
	if len(aDims) != len(bDims) || aDims[0] != bDims[0] {
		return dtype.Invalid, nil, 0, 0, 0, fmt.Errorf("%w: cache tensor shapes %v and %v are not concat-compatible", errs.ErrInvalidShape, aDims, bDims)
	}
	block := int64(1)
	for _, d := range aDims[2:] {
		block *= d
	}
	return aMeta.DType(), aDims, aDims[1], bDims[1], block, nil
}

func concatSequence(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	elementType, dims, seqA, seqB, block, err := checkConcatCompatible(a, b)
	if err != nil {
		return nil, err
	}
	aValues, _, _, err := readFlatValues(a)
	if err != nil {
		return nil, err
	}
	bValues, _, _, err := readFlatValues(b)
	if err != nil {
		return nil, err
	}
	outDims := append([]int64(nil), dims...)
	outDims[1] = seqA + seqB
	out := make([]float64, 0, len(aValues)+len(bValues))
	perBatchA := seqA * block
	perBatchB := seqB * block
	batch := dims[0]
	for batchIndex := int64(0); batchIndex < batch; batchIndex++ {
		out = append(out, aValues[batchIndex*perBatchA:(batchIndex+1)*perBatchA]...)
		out = append(out, bValues[batchIndex*perBatchB:(batchIndex+1)*perBatchB]...)
	}
	return writeFlatValues(elementType, outDims, out)
}

func sliceSequence(t *tensor.Tensor, start, end int64) (*tensor.Tensor, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	if len(dims) < 2 {
		return nil, fmt.Errorf("%w: cache tensor rank %d, want at least 2", errs.ErrInvalidShape, len(dims))
	}
	values, elementType, _, err := readFlatValues(t)
	if err != nil {
		return nil, err
	}
	block := int64(1)
	for _, d := range dims[2:] {
		block *= d
	}
	perBatch := dims[1] * block
	out := make([]float64, 0, int(end-start)*int(block)*int(dims[0]))
	for batchIndex := int64(0); batchIndex < dims[0]; batchIndex++ {
		base := batchIndex*perBatch + start*block
		out = append(out, values[base:base+(end-start)*block]...)
	}
	outDims := append([]int64(nil), dims...)
	outDims[1] = end - start
	return writeFlatValues(elementType, outDims, out)
}
