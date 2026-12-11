package inference

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GGUFTensorSource adalah sumber bobot GGUF yang materialisasi on-demand.
type GGUFTensorSource struct {
	name  string
	shape []int64
	dtype string
	quant string
	file  *interop.GGUFFile
}

func NewGGUFTensorSource(file *interop.GGUFFile, info TensorInfo) (*GGUFTensorSource, error) {
	if file == nil {
		return nil, fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	if info.Name == "" {
		return nil, fmt.Errorf("%w: tensor name is required", errs.ErrInvalidArgument)
	}
	shape := append([]int64(nil), info.Dimensions...)
	return &GGUFTensorSource{name: info.Name, shape: shape, dtype: info.DType, quant: info.QuantType, file: file}, nil
}

func (s *GGUFTensorSource) Name() string      { return s.name }
func (s *GGUFTensorSource) Shape() []int64    { return append([]int64(nil), s.shape...) }
func (s *GGUFTensorSource) DType() string     { return s.dtype }
func (s *GGUFTensorSource) QuantType() string { return s.quant }

func (s *GGUFTensorSource) Materialize(ctx context.Context) (*tensor.Tensor, error) {
	if s == nil || s.file == nil {
		return nil, fmt.Errorf("%w: tensor source is not initialized", errs.ErrInvalidState)
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	values, err := s.file.TensorFloat32(s.name)
	if err != nil {
		return nil, err
	}
	return tensor.From(values, s.shape...)
}

// LazyStorage mengembalikan storage baca-saja dari sumber tensor ini yang
// materialisasi (dekuantisasi penuh tensor ini) hanya pada ReadAt pertama.
// Ukuran storage adalah byte float32 mentah tensor. Nilai yang disajikan
// identik dengan Materialize yang di-encode little-endian.
func (s *GGUFTensorSource) LazyStorage() (storage.Storage, error) {
	if s == nil || s.file == nil {
		return nil, fmt.Errorf("%w: tensor source is not initialized", errs.ErrInvalidState)
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	numel := int64(1)
	for _, dim := range s.shape {
		if dim < 0 {
			return nil, fmt.Errorf("%w: tensor %q dimension must be non-negative", errs.ErrInvalidArgument, s.name)
		}
		if dim > 0 && numel > maxInt64/dim {
			return nil, fmt.Errorf("%w: tensor %q element count overflow", errs.ErrShapeOverflow, s.name)
		}
		numel *= dim
	}
	if numel > maxInt64/4 {
		return nil, fmt.Errorf("%w: tensor %q byte size overflow", errs.ErrShapeOverflow, s.name)
	}
	size := numel * 4
	materialize := func() ([]byte, error) {
		materialized, err := s.Materialize(context.Background())
		if err != nil {
			return nil, err
		}
		defer materialized.Close()
		values, err := tensor.Read[float32](materialized)
		if err != nil {
			return nil, err
		}
		out := make([]byte, len(values)*4)
		for i, value := range values {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(value))
		}
		return out, nil
	}
	return storage.NewLazyStorage(size, materialize)
}

// TensorMaterializationCacheConfig mengonfigurasi retensi idle cache.
type TensorMaterializationCacheConfig struct {
	// MaxIdleBytes membatasi total byte entry idle (refcount nol) yang
	// ditahan cache untuk dipakai ulang. Nol berarti tidak ada retensi:
	// entry ditutup segera saat refcount mencapai nol (perilaku default).
	MaxIdleBytes int64
	// Budget, bila diisi, direservasi sebesar byte entry saat entry
	// menjadi idle (kategori BudgetCategory). Entry yang reservasi
	// budgetnya gagal tidak ditahan (ditutup), sehingga retensi idle
	// tidak pernah melampaui anggaran eksplisit. Reservasi dilepas saat
	// entry di-revive, di-evict, atau di-Trim.
	Budget         *memory.Budget
	BudgetCategory memory.MemoryCategory // kosong berarti MemoryCache
}

// TensorMaterializationCache menyimpan hasil materialisasi per nama dengan
// refcount. Entry yang sedang aktif (refcount > 0) tidak pernah di-evict;
// hanya entry idle yang dapat di-evict (LRU) saat anggaran idle terlampaui
// atau lewat Trim.
type TensorMaterializationCache struct {
	mu             sync.Mutex
	items          map[string]*RefCountedTensor
	idle           map[string]bool
	idleOrder      []string
	idleBytes      int64
	maxIdleBytes   int64
	budget         *memory.Budget
	budgetCategory memory.MemoryCategory
}

func (c *TensorMaterializationCache) category() memory.MemoryCategory {
	if c.budgetCategory == "" {
		return memory.MemoryCache
	}
	return c.budgetCategory
}

func NewTensorMaterializationCache() *TensorMaterializationCache {
	c, _ := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{})
	return c
}

func NewTensorMaterializationCacheWithConfig(cfg TensorMaterializationCacheConfig) (*TensorMaterializationCache, error) {
	if cfg.MaxIdleBytes < 0 {
		return nil, fmt.Errorf("%w: cache max idle bytes must be non-negative", errs.ErrInvalidArgument)
	}
	switch cfg.BudgetCategory {
	case "", memory.MemoryHeap, memory.MemoryMappedVirtual, memory.MemoryCache, memory.MemoryWorkspace, memory.MemoryKVCache, memory.MemoryRequestStage:
	default:
		return nil, fmt.Errorf("%w: cache budget category %q invalid", errs.ErrInvalidArgument, cfg.BudgetCategory)
	}
	return &TensorMaterializationCache{
		items:          map[string]*RefCountedTensor{},
		idle:           map[string]bool{},
		maxIdleBytes:   cfg.MaxIdleBytes,
		budget:         cfg.Budget,
		budgetCategory: cfg.BudgetCategory,
	}, nil
}

func sourceBytes(src TensorSource) int64 {
	// Ukuran per elemen mengikuti dtype sumber; sumber GGUF selalu hasil
	// materialisasi shared float (F32 default) kecuali dinyatakan F64.
	elemSize := int64(4)
	switch strings.ToUpper(src.DType()) {
	case "F64", "FLOAT64":
		elemSize = 8
	}
	numel := int64(1)
	for _, dim := range src.Shape() {
		if dim <= 0 {
			return elemSize
		}
		if numel > (int64(^uint64(0)>>1))/dim {
			return int64(^uint64(0) >> 1)
		}
		numel *= dim
	}
	if numel > (int64(^uint64(0)>>1))/elemSize {
		return int64(^uint64(0) >> 1)
	}
	return numel * elemSize
}

// Acquire mematerialisasi tensor jika belum ada (atau sudah di-evict/di-tutup),
// lalu menaikkan refcount. Entry idle yang masih ditahan dipakai ulang tanpa
// materialisasi ulang. Caller harus memanggil Release(name) saat selesai.
func (c *TensorMaterializationCache) Acquire(ctx context.Context, src TensorSource) (*tensor.Tensor, error) {
	if c == nil || src == nil || ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	name := src.Name()
	for {
		c.mu.Lock()
		if item, ok := c.items[name]; ok {
			t, err := item.Acquire()
			if err == nil {
				// Revive (pin sesi): entry aktif kembali, jadi tidak lagi
				// idle — reservasi budget idle-nya dilepas.
				if c.idle[name] {
					delete(c.idle, name)
					c.idleBytes -= item.Bytes()
					c.removeIdleOrderLocked(name)
				}
				item.clearIdlePending()
				if res := item.takeReservation(); res != nil {
					_ = res.Release()
				}
			}
			c.mu.Unlock()
			return t, err
		}
		c.mu.Unlock()

		t, err := src.Materialize(ctx)
		if err != nil {
			return nil, err
		}
		rc, err := NewRefCountedTensor(t)
		if err != nil {
			_ = t.Close()
			return nil, err
		}
		rc.bytes = sourceBytes(src)

		c.mu.Lock()
		if _, ok := c.items[name]; ok {
			c.mu.Unlock()
			rc.destroy()
			continue
		}
		c.items[name] = rc
		c.mu.Unlock()
		return t, nil
	}
}

// Release menurunkan refcount tensor bernama. Saat refcount mencapai nol,
// entry menjadi idle dan ditahan cache bila anggaran idle mengizinkan;
// entry idle terlama di-evict (ditutup) bila anggaran terlampaui. Dengan
// anggaran idle nol (default), entry ditutup dan dihapus segera.
func (c *TensorMaterializationCache) Release(name string) error {
	if c == nil || name == "" {
		return errs.ErrInvalidArgument
	}
	c.mu.Lock()
	item, ok := c.items[name]
	if !ok {
		c.mu.Unlock()
		return fmt.Errorf("%w: tensor %q not cached", errs.ErrInvalidState, name)
	}
	refs, err := item.decRef()
	if err != nil {
		c.mu.Unlock()
		return err
	}
	if refs > 0 {
		c.mu.Unlock()
		return nil
	}
	if c.maxIdleBytes == 0 {
		delete(c.items, name)
		c.mu.Unlock()
		item.destroy()
		return nil
	}
	// Fase pending: tandai entry sebagai kandidat idle, lalu reservasi
	// budget di luar c.mu (policy queue pada budget dapat memblokir dan
	// tidak boleh menahan lock cache).
	item.markIdlePending()
	c.mu.Unlock()

	var reservation *memory.Reservation
	if c.budget != nil && item.Bytes() > 0 {
		res, err := c.budget.Reserve(context.Background(), c.category(), item.Bytes())
		if err != nil || (res != nil && !res.Satisfied()) {
			if res != nil {
				_ = res.Release()
			}
			// Tidak dapat ditahan dalam budget: tutup entry hanya bila
			// masih refcount nol; bila sudah di-revive sesi lain di
			// antaranya, biarkan hidup sebagai entry aktif.
			c.mu.Lock()
			if c.idle[name] || item.isDestroyed() {
				// Transisi idle sudah selesai oleh releaser konkuren
				// lain (atau entry sudah di-evict dan ditutup):
				// jangan hapus/hancurkan entry yang bukan milik kita.
				c.mu.Unlock()
				return nil
			}
			if item.Refs() == 0 {
				item.clearIdlePending()
				delete(c.items, name)
				c.mu.Unlock()
				item.destroy()
				return nil
			}
			c.mu.Unlock()
			return nil
		}
		reservation = res
	}

	c.mu.Lock()
	if item.Refs() > 0 {
		// Di-revive saat reservasi berlangsung: reservasi percuma dilepas.
		item.clearIdlePending()
		c.mu.Unlock()
		if reservation != nil {
			_ = reservation.Release()
		}
		return nil
	}
	if c.idle[name] || item.isDestroyed() {
		// Releaser konkuren lain sudah menyelesaikan transisi idle
		// untuk entry ini (dan mungkin sudah meng-evictnya):
		// menandai lagi akan double-count idleBytes, menduplikasi
		// idleOrder, dan menimpa reservasi yang masih hidup tanpa
		// melepasnya (bocor).
		c.mu.Unlock()
		if reservation != nil {
			_ = reservation.Release()
		}
		return nil
	}
	item.clearIdlePending()
	item.setReservation(reservation)
	c.idle[name] = true
	c.idleBytes += item.Bytes()
	c.idleOrder = append(c.idleOrder, name)
	evicted := c.evictIdleLocked()
	c.mu.Unlock()
	for _, e := range evicted {
		e.releaseReservation()
		e.destroy()
	}
	return nil
}

// evictIdleLocked menutup entry idle terlama sampai anggaran idle terpenuhi.
// Hanya boleh dipanggil dengan c.mu terpegang. Entry aktif tidak disentuh.
func (c *TensorMaterializationCache) evictIdleLocked() []*RefCountedTensor {
	var evicted []*RefCountedTensor
	for c.idleBytes > c.maxIdleBytes && len(c.idleOrder) > 0 {
		oldest := c.idleOrder[0]
		c.idleOrder = c.idleOrder[1:]
		if !c.idle[oldest] {
			continue
		}
		delete(c.idle, oldest)
		item := c.items[oldest]
		delete(c.items, oldest)
		if item != nil {
			c.idleBytes -= item.Bytes()
			evicted = append(evicted, item)
		}
	}
	if c.idleBytes < 0 {
		c.idleBytes = 0
	}
	return evicted
}

func (c *TensorMaterializationCache) removeIdleOrderLocked(name string) {
	for i, n := range c.idleOrder {
		if n == name {
			c.idleOrder = append(c.idleOrder[:i], c.idleOrder[i+1:]...)
			return
		}
	}
}
