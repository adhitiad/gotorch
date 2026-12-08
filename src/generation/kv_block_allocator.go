package generation

import (
	"context"
	"fmt"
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
// reservasi budget TASK_15. Ini adalah accounting/reservation allocator;
// layout tensor paged-attention penuh belum diimplementasikan.
type KVBlockAllocator struct {
	mu       sync.Mutex
	cfg      KVBlockConfig
	budget   *memory.Budget
	used     int
	reserved map[*KVBlockReservation]struct{}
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
	bytes := int64(blocks) * a.cfg.BlockTokens * bytesPerToken
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.cfg.MaxBlocks > 0 && a.used+blocks > a.cfg.MaxBlocks {
		return nil, fmt.Errorf("%w: KV block limit exceeded (%d/%d)", errs.ErrResourceExhausted, a.used+blocks, a.cfg.MaxBlocks)
	}
	var res *memory.Reservation
	var err error
	if a.budget != nil && bytes > 0 {
		res, err = a.budget.Reserve(ctx, a.cfg.Category, bytes)
		if err != nil {
			return nil, err
		}
	}
	r := &KVBlockReservation{alloc: a, blocks: blocks, bytes: bytes, res: res, refs: 1}
	a.used += blocks
	a.reserved[r] = struct{}{}
	return r, nil
}

func (a *KVBlockAllocator) Stats() (usedBlocks, maxBlocks int) {
	if a == nil {
		return 0, 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.used, a.cfg.MaxBlocks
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
func (r *KVBlockReservation) AddRef() {
	if r == nil || r.alloc == nil {
		return
	}
	r.alloc.mu.Lock()
	r.refs++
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
