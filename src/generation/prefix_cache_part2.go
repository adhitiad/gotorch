package generation

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

func cloneKVCache(src *KVCache) (*KVCache, error) {
	if src == nil {
		return nil, fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if src.blockAlloc != nil {
		// Mode blok: clone berbagi lease blok yang sama (retain), bukan
		// salinan data. Append berikutnya menulis ulang blok ekor, jadi
		// snapshot clone tidak pernah terkorupsi.
		dst := &KVCache{
			layers:      make([]*KVCacheEntry, len(src.layers)),
			budgets:     make([]*memory.Reservation, len(src.layers)),
			maxSeqLen:   src.maxSeqLen,
			policy:      src.policy,
			offset:      src.offset,
			blockAlloc:  src.blockAlloc,
			blockLayers: make([]*kvBlockLayer, len(src.blockLayers)),
		}
		layers, err := cloneBlockLayers(src.blockLayers)
		if err != nil {
			return nil, err
		}
		dst.blockLayers = layers
		return dst, nil
	}
	dst := &KVCache{layers: make([]*KVCacheEntry, len(src.layers)), maxSeqLen: src.maxSeqLen, policy: src.policy, offset: src.offset}
	for i, entry := range src.layers {
		if entry == nil {
			continue
		}
		cloned, err := cloneKVEntry(entry)
		if err != nil {
			_ = closeKVCache(dst)
			return nil, err
		}
		dst.layers[i] = cloned
	}
	return dst, nil
}

func cloneKVEntry(entry *KVCacheEntry) (*KVCacheEntry, error) {
	if entry == nil {
		return nil, nil
	}
	out := &KVCacheEntry{}
	var err error
	if entry.Key != nil {
		out.Key, err = entry.Key.Retain()
		if err != nil {
			return nil, err
		}
	}
	if entry.Value != nil {
		out.Value, err = entry.Value.Retain()
		if err != nil {
			if out.Key != nil {
				_ = out.Key.Close()
			}
			return nil, err
		}
	}
	return out, nil
}

func closeKVCache(cache *KVCache) error {
	if cache == nil {
		return nil
	}
	if cache.blockAlloc != nil {
		return cache.Close()
	}
	var firstErr error
	for i := range cache.layers {
		e := cache.layers[i]
		if e == nil {
			continue
		}
		if e.Key != nil {
			if err := e.Key.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
			e.Key = nil
		}
		if e.Value != nil {
			if err := e.Value.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
			e.Value = nil
		}
		cache.layers[i] = nil
	}
	cache.offset = 0
	return firstErr
}

func (c *PrefixCache) GetLongest(prefix []int64) (*KVCache, int, bool) {
	return c.getLongest(prefix, PrefixCacheKey{}, false)
}

// GetLongestWithKey mencari prefix terpanjang untuk semantic key yang terbukti.
func (c *PrefixCache) GetLongestWithKey(key PrefixCacheKey, prefix []int64) (*KVCache, int, bool) {
	return c.getLongest(prefix, key, true)
}

func (c *PrefixCache) getLongest(prefix []int64, key PrefixCacheKey, keyed bool) (*KVCache, int, bool) {
	if c == nil || len(prefix) < 2 {
		return nil, 0, false
	}
	if c.cfg.RequireSemanticKey && !key.Proven() {
		return nil, 0, false
	}
	for n := len(prefix) - 1; n > 0; n-- {
		if cache, _, ok := c.get(prefix[:n], key, keyed); ok {
			return cache, n, true
		}
	}
	return nil, 0, false
}
