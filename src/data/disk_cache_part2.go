package data

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Delete menghapus entry dan filenya. Menghapus kunci yang tidak ada bukan error.
func (c *DiskCache[V]) Delete(ctx context.Context, key string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil disk cache", errs.ErrInvalidState)
	}
	if key == "" {
		return fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	c.removeLocked(diskCacheEntryName(key))
	return nil
}

// Len mengembalikan jumlah entry hidup (yang kedaluwarsa dibersihkan dulu).
func (c *DiskCache[V]) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0
	}
	c.purgeExpiredLocked(c.now())
	return len(c.index)
}

// TotalBytes mengembalikan total byte file entry hidup.
func (c *DiskCache[V]) TotalBytes() int64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0
	}
	c.purgeExpiredLocked(c.now())
	return c.totalByte
}

// Close menandai cache tertutup; file entry tetap di disk untuk dibaca
// instance berikutnya. Idempoten.
func (c *DiskCache[V]) Close() error {
	if c == nil {
		return fmt.Errorf("%w: nil disk cache", errs.ErrInvalidState)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	return nil
}
