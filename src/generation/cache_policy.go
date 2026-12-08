package generation

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// CacheEvictionPolicy menentukan perilaku cache saat sequence baru tidak
// muat dalam kapasitas. Kebijakan eksplisit mencegah eviction diam-diam.
type CacheEvictionPolicy string

const (
	// CacheEvictionReject menolak generation bila cache penuh. Ini adalah
	// default dan satu-satunya kebijakan yang aman tanpa offset posisi.
	CacheEvictionReject CacheEvictionPolicy = "reject"
	// CacheEvictionOldest membuang token tertua dari depan cache. ForwardFn
	// wajib memakai KVCache.PositionOffset untuk menghitung posisi absolut
	// token baru; tanpa itu hasil attention tidak valid.
	CacheEvictionOldest CacheEvictionPolicy = "evict-oldest"
)

// CachePolicy membatasi KV cache satu stream generation.
//
// Capacity 0 berarti tanpa batas. Eviction kosong diperlakukan sebagai
// CacheEvictionReject. CacheEvictionOldest memerlukan Capacity positif.
// Budget, bila diisi, mencadangkan pertumbuhan cache per layer dari
// budget memori eksternal (kategori MemoryKVCache) melalui jalur yang
// sama dengan NewKVCacheWithBudget; reservasi lepas saat cache ditutup
// atau layer direset/dievict.
type CachePolicy struct {
	Capacity int64
	Eviction CacheEvictionPolicy
	Budget   *memory.Budget
}

// Validate memeriksa kapasitas dan kebijakan eviction.
func (p CachePolicy) Validate() error {
	if p.Capacity < 0 {
		return fmt.Errorf("%w: cache capacity %d must not be negative", errs.ErrInvalidArgument, p.Capacity)
	}
	switch p.Eviction {
	case "", CacheEvictionReject:
		return nil
	case CacheEvictionOldest:
		if p.Capacity == 0 {
			return fmt.Errorf("%w: evict-oldest requires a positive capacity", errs.ErrInvalidArgument)
		}
		return nil
	default:
		return fmt.Errorf("%w: unknown cache eviction policy %q", errs.ErrInvalidArgument, p.Eviction)
	}
}

func (p CachePolicy) normalized() CachePolicy {
	if p.Eviction == "" {
		p.Eviction = CacheEvictionReject
	}
	return p
}

// prepareCache memastikan cache muat untuk input berikutnya. Pada kebijakan
// reject, kelebihan kapasitas adalah error sebelum ForwardFn dipanggil. Pada
// kebijakan evict-oldest, token tertua dibuang hingga tersisa ruang.
func prepareCache(cache *KVCache, policy CachePolicy, inputLen int) error {
	if policy.Capacity <= 0 {
		return nil
	}
	if inputLen < 0 {
		return fmt.Errorf("%w: negative input length", errs.ErrInvalidArgument)
	}
	need := int64(inputLen)
	if need > policy.Capacity {
		return fmt.Errorf("%w: input length %d exceeds cache capacity %d", errs.ErrResourceExhausted, need, policy.Capacity)
	}
	current, err := cache.LenAt(0)
	if err != nil {
		return err
	}
	switch policy.Eviction {
	case CacheEvictionReject:
		if current+need > policy.Capacity {
			return fmt.Errorf("%w: cache length %d plus input %d exceeds capacity %d", errs.ErrResourceExhausted, current, need, policy.Capacity)
		}
	case CacheEvictionOldest:
		keep := policy.Capacity - need
		if current > keep {
			if err := cache.EvictOldest(current - keep); err != nil {
				return err
			}
		}
	}
	return nil
}
