package data

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CacheCodec menserialisasi nilai cache disk. Marshal/Unmarshal dimiliki
// pemanggil; codec yang sama harus dipakai untuk membaca cache yang ditulis
// instance sebelumnya (perubahan codec = invalidasi manual lewat Delete
// atau penggantian direktori root).
type CacheCodec[V any] struct {
	Marshal   func(V) ([]byte, error)
	Unmarshal func([]byte) (V, error)
}

const (
	diskCacheMagic      = "GTCH1\x00\x00\x00"
	diskCacheHeaderSize = 8 + 8 + 8 + 32 // magic + expiry + payload len + sha256
)

type diskCacheEntry struct {
	key       string
	size      int64 // ukuran file entry di disk
	expiresAt time.Time
	seq       uint64 // urutan akses terakhir untuk eviksi LRU
}

// DiskCache adalah Cache[V] persisten di direktori lokal: satu file per
// entry bernama SHA-256(kunci), berisi header magic + waktu kedaluwarsa +
// panjang payload + SHA-256(payload) lalu payload dari codec. Batas entry
// dan byte ditegakkan dengan eviksi LRU; TTL disimpan di header sehingga
// berlaku lintas restart. Semua operasi terserialisasi oleh satu mutex
// (kesederhanaan dan keamanan file lebih utama daripada throughput di
// sini). Close hanya menandai cache tertutup; file entry tetap ada dan
// dapat dibaca instance berikutnya pada root yang sama.
type DiskCache[V any] struct {
	mu        sync.Mutex
	root      string
	opts      CacheOptions
	codec     CacheCodec[V]
	now       func() time.Time
	index     map[string]*diskCacheEntry
	totalByte int64
	seq       uint64
	closed    bool
}

var _ Cache[any] = (*DiskCache[any])(nil)

// NewDiskCache membuka (membuat bila perlu) direktori cache dan membangun
// indeks dari file entry yang ada. File korup atau kedaluwarsa pada saat
// pemindaian dihapus dan tidak diindeks.
func NewDiskCache[V any](root string, opts CacheOptions, codec CacheCodec[V]) (*DiskCache[V], error) {
	if err := opts.Validate(); err != nil {
		return nil, err
	}
	if opts.MaxEntries <= 0 {
		return nil, fmt.Errorf("%w: max cache entries must be positive, got %d", errs.ErrInvalidArgument, opts.MaxEntries)
	}
	if codec.Marshal == nil || codec.Unmarshal == nil {
		return nil, fmt.Errorf("%w: disk cache codec requires marshal and unmarshal functions", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(root) == "" {
		return nil, fmt.Errorf("%w: empty disk cache root", errs.ErrInvalidArgument)
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, fmt.Errorf("%w: create disk cache root %q: %w", errs.ErrInvalidArgument, root, err)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	cache := &DiskCache[V]{
		root:  root,
		opts:  opts,
		codec: codec,
		now:   now,
		index: make(map[string]*diskCacheEntry),
	}
	if err := cache.scanLocked(); err != nil {
		return nil, err
	}
	return cache, nil
}

func diskCacheEntryName(key string) string {
	digest := sha256.Sum256([]byte(key))
	return hex.EncodeToString(digest[:]) + ".entry"
}

func (c *DiskCache[V]) entryPath(key string) string {
	return filepath.Join(c.root, diskCacheEntryName(key))
}

// scanLocked membangun indeks dari file *.entry yang ada. Entry korup atau
// kedaluwarsa dihapus. Urutan eviksi awal mengikuti waktu modifikasi file
// (terlama paling duluan dieviksi).
func (c *DiskCache[V]) scanLocked() error {
	now := c.now()
	entries, err := os.ReadDir(c.root)
	if err != nil {
		return fmt.Errorf("%w: read disk cache root %q: %w", errs.ErrInvalidArgument, c.root, err)
	}
	type scanned struct {
		name      string
		size      int64
		expiresAt time.Time
		modTime   time.Time
	}
	var valid []scanned
	for _, dirEntry := range entries {
		if dirEntry.IsDir() || !strings.HasSuffix(dirEntry.Name(), ".entry") {
			continue
		}
		full := filepath.Join(c.root, dirEntry.Name())
		info, err := dirEntry.Info()
		if err != nil {
			continue
		}
		expiresAt, headerErr := readDiskCacheHeader(full, info.Size())
		if headerErr != nil || isExpired(expiresAt, now) {
			_ = os.Remove(full)
			continue
		}
		valid = append(valid, scanned{name: dirEntry.Name(), size: info.Size(), expiresAt: expiresAt, modTime: info.ModTime()})
	}
	sort.Slice(valid, func(i, j int) bool { return valid[i].modTime.Before(valid[j].modTime) })
	for _, item := range valid {
		c.seq++
		c.index[item.name] = &diskCacheEntry{key: strings.TrimSuffix(item.name, ".entry"), size: item.size, expiresAt: item.expiresAt, seq: c.seq}
		c.totalByte += item.size
	}
	c.evictLocked()
	return nil
}

func isExpired(expiresAt, now time.Time) bool {
	return !expiresAt.IsZero() && !now.Before(expiresAt)
}

func readDiskCacheHeader(full string, size int64) (time.Time, error) {
	if size < diskCacheHeaderSize {
		return time.Time{}, fmt.Errorf("entry too small")
	}
	file, err := os.Open(full)
	if err != nil {
		return time.Time{}, err
	}
	defer file.Close()
	header := make([]byte, diskCacheHeaderSize)
	if _, err := io.ReadFull(file, header); err != nil {
		return time.Time{}, err
	}
	if string(header[:8]) != diskCacheMagic {
		return time.Time{}, fmt.Errorf("bad magic")
	}
	payloadLen := binary.LittleEndian.Uint64(header[16:24])
	if int64(payloadLen) != size-diskCacheHeaderSize {
		return time.Time{}, fmt.Errorf("payload length mismatch")
	}
	expiryNano := int64(binary.LittleEndian.Uint64(header[8:16]))
	if expiryNano == 0 {
		return time.Time{}, nil // nol berarti tidak kedaluwarsa
	}
	return time.Unix(0, expiryNano).UTC(), nil
}

func (c *DiskCache[V]) expiryFrom(now time.Time) time.Time {
	if c.opts.TTL == 0 {
		return time.Time{}
	}
	return now.Add(c.opts.TTL)
}

func (c *DiskCache[V]) removeLocked(name string) {
	entry, ok := c.index[name]
	if !ok {
		return
	}
	delete(c.index, name)
	c.totalByte -= entry.size
	_ = os.Remove(filepath.Join(c.root, name))
}

func (c *DiskCache[V]) purgeExpiredLocked(now time.Time) {
	for name, entry := range c.index {
		if isExpired(entry.expiresAt, now) {
			c.removeLocked(name)
		}
	}
}

func (c *DiskCache[V]) evictLocked() {
	for len(c.index) > c.opts.MaxEntries || (c.opts.MaxBytes > 0 && c.totalByte > c.opts.MaxBytes) {
		var oldestName string
		var oldestSeq uint64 = ^uint64(0)
		for name, entry := range c.index {
			if entry.seq < oldestSeq {
				oldestSeq = entry.seq
				oldestName = name
			}
		}
		if oldestName == "" {
			return
		}
		c.removeLocked(oldestName)
	}
}

// Get membaca entry dari disk dan memverifikasi integritasnya (magic,
// panjang payload, SHA-256). Entry korup, tidak dapat di-decode, atau
// kedaluwarsa dihapus dan dilaporkan sebagai miss; pemanggil dapat
// menghitung ulang nilainya.
func (c *DiskCache[V]) Get(ctx context.Context, key string) (V, bool, error) {
	var zero V
	if err := checkContext(ctx); err != nil {
		return zero, false, err
	}
	if c == nil {
		return zero, false, fmt.Errorf("%w: nil disk cache", errs.ErrInvalidState)
	}
	if key == "" {
		return zero, false, fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return zero, false, fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	name := diskCacheEntryName(key)
	entry, ok := c.index[name]
	if !ok {
		return zero, false, nil
	}
	if isExpired(entry.expiresAt, c.now()) {
		c.removeLocked(name)
		return zero, false, nil
	}
	data, err := os.ReadFile(filepath.Join(c.root, name))
	if err != nil {
		c.removeLocked(name)
		return zero, false, nil
	}
	value, valid := decodeDiskCacheEntry(data, c.codec)
	if !valid {
		c.removeLocked(name)
		return zero, false, nil
	}
	c.seq++
	entry.seq = c.seq
	return value, true, nil
}

func decodeDiskCacheEntry[V any](data []byte, codec CacheCodec[V]) (V, bool) {
	var zero V
	if len(data) < diskCacheHeaderSize || string(data[:8]) != diskCacheMagic {
		return zero, false
	}
	payloadLen := binary.LittleEndian.Uint64(data[16:24])
	payload := data[diskCacheHeaderSize:]
	if uint64(len(payload)) != payloadLen {
		return zero, false
	}
	digest := sha256.Sum256(payload)
	if !bytes.Equal(digest[:], data[24:diskCacheHeaderSize]) {
		return zero, false
	}
	value, err := codec.Unmarshal(payload)
	if err != nil {
		return zero, false
	}
	return value, true
}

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
