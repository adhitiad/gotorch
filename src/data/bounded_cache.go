package data

import (
	"container/list"
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CacheOptions mengonfigurasi cache berbatas (memori dan disk).
type CacheOptions struct {
	// MaxEntries membatasi jumlah entry; wajib positif pada konstruktor.
	MaxEntries int
	// MaxBytes membatasi total byte menurut sizer (memori) atau ukuran
	// file entry (disk); nol berarti tanpa batas byte.
	MaxBytes int64
	// TTL adalah umur maksimum entry sejak Put; nol berarti tidak kedaluwarsa.
	TTL time.Duration
	// Now adalah sumber waktu; nil berarti time.Now. Dipakai untuk TTL dan
	// injeksi jam pada test.
	Now func() time.Time
}

// Validate memeriksa opsi cache.
func (o CacheOptions) Validate() error {
	if o.MaxEntries < 0 {
		return fmt.Errorf("%w: negative max cache entries %d", errs.ErrInvalidArgument, o.MaxEntries)
	}
	if o.MaxBytes < 0 {
		return fmt.Errorf("%w: negative max cache bytes %d", errs.ErrInvalidArgument, o.MaxBytes)
	}
	if o.TTL < 0 {
		return fmt.Errorf("%w: negative cache TTL %v", errs.ErrInvalidArgument, o.TTL)
	}
	return nil
}

// CacheSizer mengestimasi ukuran satu nilai cache dalam byte untuk
// penegakan MaxBytes pada cache memori.
type CacheSizer[V any] func(V) (int64, error)

type boundedCacheEntry[V any] struct {
	key       string
	value     V
	size      int64
	expiresAt time.Time // nol berarti tidak kedaluwarsa
}

// BoundedMemoryCache adalah Cache[V] LRU dalam memori dengan tiga batas
// sekaligus: jumlah entry, total byte menurut CacheSizer, dan TTL per
// entry. Eviksi selalu dari entry terlama (paling tidak baru dipakai).
// BoundedMemoryCache aman dipakai bersamaan.
type BoundedMemoryCache[V any] struct {
	mu        sync.Mutex
	items     map[string]*list.Element
	order     *list.List
	opts      CacheOptions
	sizer     CacheSizer[V]
	now       func() time.Time
	totalByte int64
	closed    bool
}

var _ Cache[any] = (*BoundedMemoryCache[any])(nil)

// NewBoundedMemoryCache membentuk cache memori dari opsi. MaxEntries wajib
// positif. MaxBytes positif mewajibkan sizer non-nil; sizer boleh nil bila
// MaxBytes nol (ukuran tidak ditrack).
func NewBoundedMemoryCache[V any](opts CacheOptions, sizer CacheSizer[V]) (*BoundedMemoryCache[V], error) {
	if err := opts.Validate(); err != nil {
		return nil, err
	}
	if opts.MaxEntries <= 0 {
		return nil, fmt.Errorf("%w: max cache entries must be positive, got %d", errs.ErrInvalidArgument, opts.MaxEntries)
	}
	if opts.MaxBytes > 0 && sizer == nil {
		return nil, fmt.Errorf("%w: max cache bytes requires a sizer", errs.ErrInvalidArgument)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &BoundedMemoryCache[V]{
		items: make(map[string]*list.Element),
		order: list.New(),
		opts:  opts,
		sizer: sizer,
		now:   now,
	}, nil
}

func (c *BoundedMemoryCache[V]) expiryFrom(now time.Time) time.Time {
	if c.opts.TTL == 0 {
		return time.Time{}
	}
	return now.Add(c.opts.TTL)
}

func (c *BoundedMemoryCache[V]) removeElementLocked(element *list.Element) {
	entry := element.Value.(*boundedCacheEntry[V])
	c.order.Remove(element)
	delete(c.items, entry.key)
	c.totalByte -= entry.size
}

// purgeExpiredLocked menghapus semua entry kedaluwarsa dan mengembalikan
// jumlah byte yang dibebaskan. Pemanggil memegang c.mu.
func (c *BoundedMemoryCache[V]) purgeExpiredLocked(now time.Time) int64 {
	var freed int64
	for element := c.order.Back(); element != nil; {
		previous := element.Prev()
		entry := element.Value.(*boundedCacheEntry[V])
		if !entry.expiresAt.IsZero() && !now.Before(entry.expiresAt) {
			freed += entry.size
			c.removeElementLocked(element)
		}
		element = previous
	}
	return freed
}

func (c *BoundedMemoryCache[V]) evictLocked() {
	for c.order.Len() > c.opts.MaxEntries || (c.opts.MaxBytes > 0 && c.totalByte > c.opts.MaxBytes) {
		oldest := c.order.Back()
		if oldest == nil {
			return
		}
		c.removeElementLocked(oldest)
	}
}

// Get mengembalikan nilai untuk kunci, atau miss bila tidak ada atau sudah
// kedaluwarsa (entry kedaluwarsa dihapus). Entry yang terbaca menjadi yang
// terbaru.
func (c *BoundedMemoryCache[V]) Get(ctx context.Context, key string) (V, bool, error) {
	var zero V
	if err := checkContext(ctx); err != nil {
		return zero, false, err
	}
	if c == nil {
		return zero, false, fmt.Errorf("%w: nil cache", errs.ErrInvalidState)
	}
	if key == "" {
		return zero, false, fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return zero, false, fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	element, ok := c.items[key]
	if !ok {
		return zero, false, nil
	}
	entry := element.Value.(*boundedCacheEntry[V])
	if !entry.expiresAt.IsZero() && !c.now().Before(entry.expiresAt) {
		c.removeElementLocked(element)
		return zero, false, nil
	}
	c.order.MoveToFront(element)
	return entry.value, true, nil
}

// Put menyimpan nilai. Ukuran dihitung dengan sizer bila tersedia; entry
// yang sendiri melebihi MaxBytes ditolak. Entry terlama dieviksi sampai
// batas entry dan byte terpenuhi.
func (c *BoundedMemoryCache[V]) Put(ctx context.Context, key string, value V) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil cache", errs.ErrInvalidState)
	}
	if key == "" {
		return fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	var size int64
	if c.sizer != nil {
		estimated, err := c.sizer(value)
		if err != nil {
			return fmt.Errorf("cache sizer: %w", err)
		}
		if estimated < 0 {
			return fmt.Errorf("%w: negative cache entry size %d", errs.ErrInvalidArgument, estimated)
		}
		size = estimated
	}
	if c.opts.MaxBytes > 0 && size > c.opts.MaxBytes {
		return fmt.Errorf("%w: cache entry size %d exceeds limit %d bytes", errs.ErrInvalidArgument, size, c.opts.MaxBytes)
	}
	now := c.now()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	c.purgeExpiredLocked(now)
	expiresAt := c.expiryFrom(now)
	if element, ok := c.items[key]; ok {
		entry := element.Value.(*boundedCacheEntry[V])
		c.totalByte -= entry.size
		entry.value = value
		entry.size = size
		entry.expiresAt = expiresAt
		c.totalByte += size
		c.order.MoveToFront(element)
	} else {
		element := c.order.PushFront(&boundedCacheEntry[V]{key: key, value: value, size: size, expiresAt: expiresAt})
		c.items[key] = element
		c.totalByte += size
	}
	c.evictLocked()
	return nil
}

// Delete menghapus kunci. Menghapus kunci yang tidak ada bukan error.
func (c *BoundedMemoryCache[V]) Delete(ctx context.Context, key string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil cache", errs.ErrInvalidState)
	}
	if key == "" {
		return fmt.Errorf("%w: empty cache key", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("%w: cache closed", errs.ErrInvalidState)
	}
	if element, ok := c.items[key]; ok {
		c.removeElementLocked(element)
	}
	return nil
}

// Len mengembalikan jumlah entry hidup (yang kedaluwarsa dibersihkan dulu).
func (c *BoundedMemoryCache[V]) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0
	}
	c.purgeExpiredLocked(c.now())
	return len(c.items)
}

// TotalBytes mengembalikan total byte entry hidup menurut sizer.
func (c *BoundedMemoryCache[V]) TotalBytes() int64 {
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

// Close mengosongkan cache dan bersifat idempoten. Operasi setelah Close
// mengembalikan error yang membungkus errs.ErrInvalidState.
func (c *BoundedMemoryCache[V]) Close() error {
	if c == nil {
		return fmt.Errorf("%w: nil cache", errs.ErrInvalidState)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	c.items = make(map[string]*list.Element)
	c.order.Init()
	c.totalByte = 0
	return nil
}
