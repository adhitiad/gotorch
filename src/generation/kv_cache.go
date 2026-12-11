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
// Nilai numLayers negatif diperlakukan sebagai 0 (bug-hunt D7:
// sebelumnya make([]*KVCacheEntry, -1) panic); konstruktor yang
// mengembalikan error menolak negatif secara eksplisit.
func NewKVCache(numLayers int) *KVCache {
	if numLayers < 0 {
		numLayers = 0
	}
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
	if numLayers < 0 {
		return nil, fmt.Errorf("%w: KV cache layer count must be non-negative, got %d", errs.ErrInvalidArgument, numLayers)
	}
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
