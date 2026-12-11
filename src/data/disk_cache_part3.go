package data

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
)

// Put menulis entry secara atomik (file temp + sync + rename) lalu
// mengevksi entry terlama sampai batas terpenuhi. Entry yang sendiri
// melebihi MaxBytes ditolak.
func (c *DiskCache[V]) Put(ctx context.Context, key string, value V) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil disk cache", errs.ErrInvalidState)
	}
	if key == "" {
		return fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	payload, err := c.codec.Marshal(value)
	if err != nil {
		return fmt.Errorf("disk cache marshal: %w", err)
	}
	now := c.now()
	expiresAt := c.expiryFrom(now)
	var expiryNano int64
	if !expiresAt.IsZero() {
		expiryNano = expiresAt.UnixNano()
	}
	digest := sha256.Sum256(payload)
	var buf bytes.Buffer
	buf.WriteString(diskCacheMagic)
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], uint64(expiryNano))
	buf.Write(word[:])
	binary.LittleEndian.PutUint64(word[:], uint64(len(payload)))
	buf.Write(word[:])
	buf.Write(digest[:])
	buf.Write(payload)
	fileBytes := buf.Bytes()
	if c.opts.MaxBytes > 0 && int64(len(fileBytes)) > c.opts.MaxBytes {
		return fmt.Errorf("%w: disk cache entry size %d exceeds limit %d bytes", errs.ErrInvalidArgument, len(fileBytes), c.opts.MaxBytes)
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	c.purgeExpiredLocked(now)
	name := diskCacheEntryName(key)
	tmp, err := os.CreateTemp(c.root, ".tmp-*")
	if err != nil {
		return fmt.Errorf("create disk cache temp: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(fileBytes); err != nil {
		cleanup()
		return fmt.Errorf("write disk cache entry: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("sync disk cache entry: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("close disk cache entry: %w", err)
	}
	if err := os.Rename(tmpName, filepath.Join(c.root, name)); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("rename disk cache entry: %w", err)
	}
	if old, exists := c.index[name]; exists {
		c.totalByte -= old.size
	}
	c.seq++
	c.index[name] = &diskCacheEntry{key: name, size: int64(len(fileBytes)), expiresAt: expiresAt, seq: c.seq}
	c.totalByte += int64(len(fileBytes))
	c.evictLocked()
	return nil
}
