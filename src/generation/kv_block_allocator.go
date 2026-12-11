package generation

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// KVBlockConfig mengatur allocator blok KV-cache.
type KVBlockConfig struct {
	BlockTokens int64
	MaxBlocks   int
	Category    memory.MemoryCategory
}

func (c KVBlockConfig) normalized() KVBlockConfig {
	if c.BlockTokens <= 0 {
		c.BlockTokens = 16
	}
	if c.MaxBlocks < 0 {
		c.MaxBlocks = 0
	}
	if c.Category == "" {
		c.Category = memory.MemoryKVCache
	}
	return c
}

// KVBlockAllocator adalah allocator blok bounded yang memetakan blok KV ke
// reservasi budget TASK_15. Selain reservasi metadata, allocator ini juga
// meminjamkan blok tensor aktual lewat AcquireTensorBlock (T30.2) dari pool
// yang dibatasi MaxBlocks yang sama; kernel attention paged per blok belum
// ada (compute tetap memakai tensor kontinu hasil materialisasi blok).
type KVBlockAllocator struct {
	mu           sync.Mutex
	cfg          KVBlockConfig
	budget       *memory.Budget
	used         int
	reserved     map[*KVBlockReservation]struct{}
	pool         []*TensorBlock
	tensorLeased int
	tensorPooled int
	closed       bool
}

// KVBlockReservation mewakili kepemilikan blok KV.
type KVBlockReservation struct {
	alloc  *KVBlockAllocator
	blocks int
	bytes  int64
	res    *memory.Reservation
	refs   int
}

func NewKVBlockAllocator(cfg KVBlockConfig, budget *memory.Budget) *KVBlockAllocator {
	cfg = cfg.normalized()
	return &KVBlockAllocator{cfg: cfg, budget: budget, reserved: map[*KVBlockReservation]struct{}{}}
}

func (a *KVBlockAllocator) Reserve(ctx context.Context, tokens int64, bytesPerToken int64) (*KVBlockReservation, error) {
	if a == nil {
		return nil, fmt.Errorf("%w: nil KV block allocator", errs.ErrInvalidArgument)
	}
	if tokens < 0 || bytesPerToken < 0 {
		return nil, fmt.Errorf("%w: negative KV reservation", errs.ErrInvalidArgument)
	}
	blocks := blocksForTokens(tokens, a.cfg.BlockTokens)
	// bytes dihitung dengan penjaga overflow sebelum reservasi apa pun:
	// produk yang wrap ke nol/negatif tidak boleh melewati budget.
	if a.cfg.BlockTokens > 0 && int64(blocks) > math.MaxInt64/a.cfg.BlockTokens {
		return nil, errs.ErrShapeOverflow
	}
	pairBytes := int64(blocks) * a.cfg.BlockTokens
	if bytesPerToken > 0 && pairBytes > math.MaxInt64/bytesPerToken {
		return nil, errs.ErrShapeOverflow
	}
	bytes := pairBytes * bytesPerToken
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil, fmt.Errorf("%w: KV block allocator is closed", errs.ErrInvalidState)
	}
	if a.cfg.MaxBlocks > 0 && a.used+a.tensorLeased+a.tensorPooled+blocks > a.cfg.MaxBlocks {
		a.mu.Unlock()
		return nil, fmt.Errorf("%w: KV block limit exceeded (%d/%d)", errs.ErrResourceExhausted, a.used+a.tensorLeased+a.tensorPooled+blocks, a.cfg.MaxBlocks)
	}
	a.mu.Unlock()
	// Budget.Reserve dapat memblokir (policy queue) dan tidak boleh
	// dipanggil dengan a.mu terpegang: Release membutuhkan a.mu untuk
	// membebaskan reservasi yang ditunggu Reserve tersebut.
	var res *memory.Reservation
	if a.budget != nil && bytes > 0 {
		granted, err := a.budget.Reserve(ctx, a.cfg.Category, bytes)
		if err != nil {
			return nil, err
		}
		if !granted.Satisfied() || granted.Bytes() != bytes {
			grantBytes, requested := granted.Bytes(), granted.Requested()
			_ = granted.Release()
			return nil, fmt.Errorf("%w: KV block budget grant %d of %d bytes", memory.ErrMemoryLimit, grantBytes, requested)
		}
		res = granted
	}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		if res != nil {
			_ = res.Release()
		}
		return nil, fmt.Errorf("%w: KV block allocator is closed", errs.ErrInvalidState)
	}
	if a.cfg.MaxBlocks > 0 && a.used+a.tensorLeased+a.tensorPooled+blocks > a.cfg.MaxBlocks {
		a.mu.Unlock()
		if res != nil {
			_ = res.Release()
		}
		return nil, fmt.Errorf("%w: KV block limit exceeded (%d/%d)", errs.ErrResourceExhausted, a.used+a.tensorLeased+a.tensorPooled+blocks, a.cfg.MaxBlocks)
	}
	r := &KVBlockReservation{alloc: a, blocks: blocks, bytes: bytes, res: res, refs: 1}
	a.used += blocks
	a.reserved[r] = struct{}{}
	a.mu.Unlock()
	return r, nil
}

// Stats mengembalikan total blok terpakai dari kedua mekanisme:
// reservasi metadata (Reserve) ditambah blok tensor (leased+pooled).
func (a *KVBlockAllocator) Stats() (usedBlocks, maxBlocks int) {
	if a == nil {
		return 0, 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.used + a.tensorLeased + a.tensorPooled, a.cfg.MaxBlocks
}

func (r *KVBlockReservation) Blocks() int {
	if r == nil {
		return 0
	}
	return r.blocks
}
func (r *KVBlockReservation) Bytes() int64 {
	if r == nil {
		return 0
	}
	return r.bytes
}

// AddRef menambah referensi sharing (block sharing). Bukan COW tensor data.
// Reservasi yang sudah terlepas penuh (refs==0) tidak dapat dihidupkan
// kembali: AddRef menjadi no-op agar pelepasan berikutnya tidak
// mengurangkan used dua kali (seperti TensorBlock.Retain yang menolak).
func (r *KVBlockReservation) AddRef() {
	if r == nil || r.alloc == nil {
		return
	}
	r.alloc.mu.Lock()
	if r.refs > 0 {
		r.refs++
	}
	r.alloc.mu.Unlock()
}

// Release melepas satu referensi; saat refs==0 blok dikembalikan ke budget.
func (r *KVBlockReservation) Release() error {
	if r == nil || r.alloc == nil {
		return nil
	}
	r.alloc.mu.Lock()
	if r.refs <= 0 {
		r.alloc.mu.Unlock()
		return nil
	}
	r.refs--
	if r.refs > 0 {
		r.alloc.mu.Unlock()
		return nil
	}
	delete(r.alloc.reserved, r)
	r.alloc.used -= r.blocks
	res := r.res
	r.res = nil
	r.alloc.mu.Unlock()
	if res != nil {
		return res.Release()
	}
	return nil
}

func blocksForTokens(tokens, blockTokens int64) int {
	if tokens <= 0 {
		return 0
	}
	if blockTokens <= 0 {
		blockTokens = 16
	}
	n := tokens / blockTokens
	if tokens%blockTokens != 0 {
		n++
	}
	if n > int64(int(^uint(0)>>1)) {
		return int(^uint(0) >> 1)
	}
	return int(n)
}
