package registry

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// CachePolicy membatasi cache lokal berbasis entry.
type CachePolicy struct {
	MaxEntries int
	MaxBytes   int64
}

func (p CachePolicy) Validate() error {
	if p.MaxEntries <= 0 {
		return fmt.Errorf("%w: MaxEntries must be positive", errs.ErrInvalidArgument)
	}
	if p.MaxBytes <= 0 {
		return fmt.Errorf("%w: MaxBytes must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

type cacheItem struct {
	key   string
	entry Entry
	size  int64
}

// EntryCache adalah cache bounded in-memory dengan eviction FIFO deterministik.
// Ini untuk metadata/artifact record lokal; bukan penyimpanan bytes model.
type EntryCache struct {
	mu     sync.Mutex
	policy CachePolicy
	items  map[string]cacheItem
	order  []string
	used   int64
}

func NewEntryCache(policy CachePolicy) (*EntryCache, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	return &EntryCache{policy: policy, items: map[string]cacheItem{}}, nil
}

func (c *EntryCache) Get(key string) (Entry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	it, ok := c.items[key]
	if !ok {
		return Entry{}, false
	}
	return it.entry.Clone(), true
}

func (c *EntryCache) Put(key string, entry Entry, sizeBytes int64) error {
	if c == nil {
		return fmt.Errorf("%w: nil entry cache", errs.ErrInvalidArgument)
	}
	if key == "" || sizeBytes <= 0 {
		return fmt.Errorf("%w: invalid cache key/size", errs.ErrInvalidArgument)
	}
	if err := entry.Validate(); err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.items[key]; exists {
		return nil
	}
	if sizeBytes > c.policy.MaxBytes {
		return fmt.Errorf("%w: cache item exceeds MaxBytes", errs.ErrInvalidArgument)
	}
	for (len(c.items) >= c.policy.MaxEntries || c.used+sizeBytes > c.policy.MaxBytes) && len(c.order) > 0 {
		evict := c.order[0]
		c.order = c.order[1:]
		if old, ok := c.items[evict]; ok {
			delete(c.items, evict)
			c.used -= old.size
		}
	}
	c.items[key] = cacheItem{key: key, entry: entry.Clone(), size: sizeBytes}
	c.order = append(c.order, key)
	c.used += sizeBytes
	return nil
}

func (c *EntryCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.items)
}
