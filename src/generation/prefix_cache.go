package generation

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strconv"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PrefixCacheConfig membatasi cache prefix/KV.
type PrefixCacheConfig struct {
	// MaxEntries adalah jumlah prefix yang disimpan. Nol berarti 1.
	MaxEntries int
	// MaxTokens adalah total token (jumlah sequence layer 0 dari semua entri)
	// yang boleh disimpan. Nol berarti tanpa batas token selain MaxEntries.
	MaxTokens int64
	// MaxBytes membatasi total byte KV tensor yang dipegang cache. Nol berarti tanpa batas byte eksplisit.
	MaxBytes int64
	// RequireSemanticKey menolak reuse token-only tanpa semantic key yang terbukti.
	RequireSemanticKey bool
}

func (c PrefixCacheConfig) normalized() PrefixCacheConfig {
	if c.MaxEntries <= 0 {
		c.MaxEntries = 1
	}
	if c.MaxTokens < 0 {
		c.MaxTokens = 0
	}
	if c.MaxBytes < 0 {
		c.MaxBytes = 0
	}
	return c
}

// PrefixCache menyimpan snapshot KV cache untuk prefix token yang sama.
// Cache ini bounded, thread-safe, dan menjaga isolasi dengan me-retain tensor
// saat Put/Get sehingga setiap pemilik dapat menutup handle-nya sendiri.
// Entri dengan PositionOffset != 0 ditolak karena offset eviction tidak
// portable ke request baru.
type PrefixCache struct {
	mu          sync.Mutex
	cfg         PrefixCacheConfig
	entries     map[string]*prefixEntry
	order       []string
	totalTokens int64
	totalBytes  int64
}

type prefixEntry struct {
	key      string
	semantic string
	tokens   []int64
	cache    *KVCache
	tokensN  int64
	bytesN   int64
}

// NewPrefixCache membuat prefix cache bounded.
func NewPrefixCache(cfg PrefixCacheConfig) *PrefixCache {
	cfg = cfg.normalized()
	return &PrefixCache{cfg: cfg, entries: make(map[string]*prefixEntry, cfg.MaxEntries)}
}

// Close melepaskan seluruh tensor yang dipegang cache.
func (c *PrefixCache) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	entries := c.entries
	order := c.order
	c.entries = make(map[string]*prefixEntry)
	c.order = nil
	c.totalTokens = 0
	c.totalBytes = 0
	c.mu.Unlock()
	var firstErr error
	for _, k := range order {
		e := entries[k]
		if e == nil || e.cache == nil {
			continue
		}
		if err := closeKVCache(e.cache); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Get mengembalikan salinan KV cache untuk prefix yang sama persis.
// Bool false berarti miss. Cache yang dikembalikan adalah handle baru dan
// harus ditutup oleh pemanggil.
func (c *PrefixCache) Get(prefix []int64) (*KVCache, bool) {
	cache, _, ok := c.get(prefix, PrefixCacheKey{}, false)
	return cache, ok
}

// GetWithKey mengembalikan salinan KV cache untuk semantic key + prefix.
// Reuse ditolak bila key tidak terbukti.
func (c *PrefixCache) GetWithKey(key PrefixCacheKey, prefix []int64) (*KVCache, bool) {
	cache, _, ok := c.get(prefix, key, true)
	return cache, ok
}

func (c *PrefixCache) get(prefix []int64, key PrefixCacheKey, keyed bool) (*KVCache, string, bool) {
	if c == nil || len(prefix) == 0 {
		return nil, "", false
	}
	if c.cfg.RequireSemanticKey && !key.Proven() {
		return nil, "", false
	}
	semantic, ok := semanticKeyString(key, keyed, c.cfg.RequireSemanticKey)
	if !ok {
		return nil, "", false
	}
	cacheKey := prefixCacheKeyWithSemantic(semantic, prefix)
	c.mu.Lock()
	e, exists := c.entries[cacheKey]
	if !exists || e.semantic != semantic || !tokensEqual(e.tokens, prefix) {
		c.mu.Unlock()
		return nil, "", false
	}
	clone, err := cloneKVCache(e.cache)
	c.mu.Unlock()
	if err != nil {
		return nil, "", false
	}
	return clone, cacheKey, true
}

// Put menyimpan salinan KV cache untuk prefix. Prefix harus cocok dengan
// panjang sequence cache (layer 0). Cache dengan offset eviction ditolak.
func (c *PrefixCache) Put(prefix []int64, cache *KVCache) error {
	return c.put(prefix, cache, PrefixCacheKey{}, false)
}

// PutWithKey menyimpan salinan KV cache untuk semantic key + prefix.
// Reuse key wajib terbukti untuk mencegah hit lintas revisi/tenant/config.
func (c *PrefixCache) PutWithKey(key PrefixCacheKey, prefix []int64, cache *KVCache) error {
	return c.put(prefix, cache, key, true)
}

func (c *PrefixCache) put(prefix []int64, cache *KVCache, key PrefixCacheKey, keyed bool) error {
	if c == nil {
		return fmt.Errorf("%w: nil prefix cache", errs.ErrInvalidArgument)
	}
	if len(prefix) == 0 {
		return fmt.Errorf("%w: prefix tokens must not be empty", errs.ErrInvalidArgument)
	}
	if cache == nil {
		return fmt.Errorf("%w: nil KV cache", errs.ErrInvalidArgument)
	}
	if c.cfg.RequireSemanticKey && !key.Proven() {
		return fmt.Errorf("%w: semantic prefix cache key required", errs.ErrInvalidArgument)
	}
	semantic, ok := semanticKeyString(key, keyed, c.cfg.RequireSemanticKey)
	if !ok {
		return fmt.Errorf("%w: semantic prefix cache key required", errs.ErrInvalidArgument)
	}
	if keyed || c.cfg.RequireSemanticKey {
		if err := validatePrefixCacheKey(key); err != nil {
			return err
		}
	}
	if cache.PositionOffset() != 0 {
		return fmt.Errorf("%w: cannot cache KV state with eviction offset", errs.ErrInvalidArgument)
	}
	seqLen, err := cache.LenAt(0)
	if err != nil {
		return err
	}
	if seqLen != int64(len(prefix)) {
		return fmt.Errorf("%w: prefix length %d does not match cache length %d", errs.ErrInvalidArgument, len(prefix), seqLen)
	}
	if c.cfg.MaxTokens > 0 && seqLen > c.cfg.MaxTokens {
		return fmt.Errorf("%w: prefix length %d exceeds MaxTokens %d", errs.ErrResourceExhausted, seqLen, c.cfg.MaxTokens)
	}
	bytesN, err := kvCacheBytes(cache)
	if err != nil {
		return err
	}
	if c.cfg.MaxBytes > 0 && bytesN > c.cfg.MaxBytes {
		return fmt.Errorf("%w: prefix cache entry %d bytes exceeds MaxBytes %d", errs.ErrResourceExhausted, bytesN, c.cfg.MaxBytes)
	}
	clone, err := cloneKVCache(cache)
	if err != nil {
		return err
	}
	cacheKey := prefixCacheKeyWithSemantic(semantic, prefix)
	c.mu.Lock()
	defer c.mu.Unlock()
	if old, exists := c.entries[cacheKey]; exists {
		if old.semantic == semantic && tokensEqual(old.tokens, prefix) {
			c.removeEntryLocked(cacheKey)
			_ = closeKVCache(old.cache)
		} else {
			_ = closeKVCache(clone)
			return fmt.Errorf("%w: prefix cache key collision", errs.ErrInvalidState)
		}
	}
	for len(c.entries) >= c.cfg.MaxEntries || (c.cfg.MaxTokens > 0 && c.totalTokens+seqLen > c.cfg.MaxTokens && len(c.order) > 0) || (c.cfg.MaxBytes > 0 && c.totalBytes+bytesN > c.cfg.MaxBytes && len(c.order) > 0) {
		c.evictOldestLocked()
	}
	if c.cfg.MaxTokens > 0 && c.totalTokens+seqLen > c.cfg.MaxTokens {
		_ = closeKVCache(clone)
		return fmt.Errorf("%w: prefix cache cannot fit %d tokens", errs.ErrResourceExhausted, seqLen)
	}
	if c.cfg.MaxBytes > 0 && c.totalBytes+bytesN > c.cfg.MaxBytes {
		_ = closeKVCache(clone)
		return fmt.Errorf("%w: prefix cache cannot fit %d bytes", errs.ErrResourceExhausted, bytesN)
	}
	e := &prefixEntry{key: cacheKey, semantic: semantic, tokens: append([]int64(nil), prefix...), cache: clone, tokensN: seqLen, bytesN: bytesN}
	c.entries[cacheKey] = e
	c.order = append(c.order, cacheKey)
	c.totalTokens += seqLen
	c.totalBytes += bytesN
	return nil
}

// Stats mengembalikan jumlah entri dan total token.
func (c *PrefixCache) Stats() (entries int, totalTokens int64) {
	if c == nil {
		return 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries), c.totalTokens
}

// StatsBytes mengembalikan jumlah entri, total token, dan total byte yang dipegang cache.
func (c *PrefixCache) StatsBytes() (entries int, totalTokens, totalBytes int64) {
	if c == nil {
		return 0, 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries), c.totalTokens, c.totalBytes
}

func (c *PrefixCache) removeEntryLocked(key string) {
	for i, k := range c.order {
		if k == key {
			c.order = append(c.order[:i], c.order[i+1:]...)
			break
		}
	}
	if e, ok := c.entries[key]; ok {
		c.totalTokens -= e.tokensN
		c.totalBytes -= e.bytesN
		delete(c.entries, key)
	}
}

func (c *PrefixCache) evictOldestLocked() {
	if len(c.order) == 0 {
		return
	}
	key := c.order[0]
	c.order = c.order[1:]
	e := c.entries[key]
	delete(c.entries, key)
	if e != nil {
		c.totalTokens -= e.tokensN
		c.totalBytes -= e.bytesN
		_ = closeKVCache(e.cache)
	}
}

func semanticKeyString(key PrefixCacheKey, keyed bool, require bool) (string, bool) {
	if keyed || require || key.Proven() || key != (PrefixCacheKey{}) {
		if !key.Proven() {
			return "", false
		}
		return key.String(), true
	}
	return "legacy-unscoped", true
}

func prefixCacheKeyWithSemantic(semantic string, prefix []int64) string {
	h := sha256.New()
	_, _ = h.Write([]byte(semantic))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(prefixCacheKey(prefix)))
	return hex.EncodeToString(h.Sum(nil))
}

func prefixCacheKey(prefix []int64) string {
	h := sha256.New()
	var buf [20]byte
	for _, id := range prefix {
		b := strconv.AppendInt(buf[:0], id, 10)
		_, _ = h.Write(b)
		_, _ = h.Write([]byte{','})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func tokensEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func kvCacheBytes(cache *KVCache) (int64, error) {
	if cache == nil {
		return 0, nil
	}
	if cache.blockAlloc != nil {
		// Akuntansi per-handle: blok yang dishare antar clone dihitung di
		// setiap cache (konservatif untuk batas MaxBytes).
		var total int64
		for _, layer := range cache.blockLayers {
			if layer == nil {
				continue
			}
			for _, block := range append(append([]*TensorBlock{}, layer.keys...), layer.values...) {
				md, err := block.Tensor().Metadata()
				if err != nil {
					return 0, err
				}
				n, err := md.Numel()
				if err != nil {
					return 0, err
				}
				sz, err := md.DType().Size()
				if err != nil {
					return 0, err
				}
				total += n * sz
			}
		}
		return total, nil
	}
	var total int64
	for _, e := range cache.layers {
		if e == nil {
			continue
		}
		for _, t := range []*tensor.Tensor{e.Key, e.Value} {
			if t == nil {
				continue
			}
			md, err := t.Metadata()
			if err != nil {
				return 0, err
			}
			n, err := md.Numel()
			if err != nil {
				return 0, err
			}
			sz, err := md.DType().Size()
			if err != nil {
				return 0, err
			}
			total += n * sz
		}
	}
	return total, nil
}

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
