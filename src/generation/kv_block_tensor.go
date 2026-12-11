package generation

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TensorBlock adalah satu blok tensor KV yang dipinjam dari
// KVBlockAllocator (T30.2). Kepemilikan tensor berpindah ke peminjam
// selama lease aktif; Release mengembalikan blok ke pool allocator bila
// pool diaktifkan (MaxBlocks positif), atau menutup tensor dan melepas
// reservasi budget-nya bila tidak. Retain menambah refcount untuk sharing
// (misalnya snapshot prefix cache) tanpa menyalin data; tensor pooled
// (refcount nol) tidak boleh di-Retain — pinjam ulang lewat Acquire.
type TensorBlock struct {
	tensor *tensor.Tensor
	alloc  *KVBlockAllocator
	res    *memory.Reservation
	refs   int
	pooled bool
}

// Tensor mengembalikan tensor blok. Dilarang menutup tensor ini secara
// langsung; gunakan Release pada lease.
func (b *TensorBlock) Tensor() *tensor.Tensor {
	if b == nil {
		return nil
	}
	return b.tensor
}

// Retain menambah refcount sharing satu lease aktif.
func (b *TensorBlock) Retain() error {
	if b == nil || b.alloc == nil {
		return fmt.Errorf("%w: nil tensor block", errs.ErrInvalidArgument)
	}
	b.alloc.mu.Lock()
	defer b.alloc.mu.Unlock()
	if b.refs <= 0 || b.pooled {
		return fmt.Errorf("%w: tensor block is not currently leased", errs.ErrInvalidState)
	}
	b.refs++
	return nil
}

// Release melepas satu referensi. Pada refcount nol, blok dikembalikan ke
// pool (bila pool aktif dan allocator belum ditutup) atau dihancurkan
// (tensor ditutup, reservasi budget dilepas). Release berlebih aman.
func (b *TensorBlock) Release() error {
	if b == nil || b.alloc == nil {
		return nil
	}
	a := b.alloc
	a.mu.Lock()
	if b.refs <= 0 {
		a.mu.Unlock()
		return nil
	}
	b.refs--
	if b.refs > 0 {
		a.mu.Unlock()
		return nil
	}
	a.tensorLeased--
	if !a.closed && a.cfg.MaxBlocks > 0 {
		b.pooled = true
		a.pool = append(a.pool, b)
		a.tensorPooled++
		a.mu.Unlock()
		return nil
	}
	t := b.tensor
	res := b.res
	b.tensor = nil
	b.res = nil
	a.mu.Unlock()
	return destroyTensorBlock(t, res)
}

// zeroTensorBlockStorage menolkan seluruh backing storage blok.
// Handle dari Tensor.Storage() bersifat borrowed: tidak
// di-retain dan tidak di-Release di sini; penulisan sinkron
// selama blok ter-lease ke pemanggil ini.
func zeroTensorBlockStorage(b *TensorBlock, size int64) error {
	handle, offset, err := b.tensor.Storage()
	if err != nil {
		return err
	}
	_, writeErr := handle.WriteAt(make([]byte, size), offset)
	return writeErr
}

func destroyTensorBlock(t *tensor.Tensor, res *memory.Reservation) error {
	var firstErr error
	if t != nil {
		if err := t.Close(); err != nil {
			firstErr = err
		}
	}
	if res != nil {
		if err := res.Release(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// AcquireTensorBlock meminjam satu blok tensor dengan dimensi persis dims.
// Urutan penegakan bound: blok pool dengan dtype/dimensi sama dipakai ulang
// bila ada; selain itu MaxBlocks diperiksa, lalu bytes direservasi dari
// budget allocator (bila dikonfigurasi) **sebelum** tensor dialokasikan —
// kegagalan reservasi tidak pernah menyisakan tensor. Tensor yang
// dikembalikan kosong (nol); peminjam wajib menulis seluruh isinya sebelum
// dibaca sebagai data valid.
func (a *KVBlockAllocator) AcquireTensorBlock(ctx context.Context, elementType dtype.DType, dims []int64) (*TensorBlock, error) {
	if a == nil {
		return nil, fmt.Errorf("%w: nil KV block allocator", errs.ErrInvalidArgument)
	}
	if len(dims) == 0 {
		return nil, fmt.Errorf("%w: tensor block dims must not be empty", errs.ErrInvalidShape)
	}
	numel := int64(1)
	for _, d := range dims {
		if d <= 0 {
			return nil, fmt.Errorf("%w: tensor block dims %v must be positive", errs.ErrInvalidShape, dims)
		}
		if numel > math.MaxInt64/d {
			return nil, errs.ErrShapeOverflow
		}
		numel *= d
	}
	elemSize, err := elementType.Size()
	if err != nil {
		return nil, err
	}
	if elemSize > 0 && numel > math.MaxInt64/elemSize {
		return nil, errs.ErrShapeOverflow
	}
	bytes := numel * elemSize

	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil, fmt.Errorf("%w: KV block allocator is closed", errs.ErrInvalidState)
	}
	for i, pooled := range a.pool {
		meta, merr := pooled.tensor.Metadata()
		if merr != nil || meta.DType() != elementType || !dimsEqual(meta.Shape().Dims(), dims) {
			continue
		}
		a.pool = append(a.pool[:i], a.pool[i+1:]...)
		pooled.pooled = false
		pooled.refs = 1
		a.tensorPooled--
		a.tensorLeased++
		a.mu.Unlock()
		// Nolkan isi lease sebelumnya (bug-hunt D8): kontrak
		// AcquireTensorBlock menjanjikan tensor kosong (nol) sama
		// seperti alokasi baru; tanpa ini peminjam membaca data
		// request sebelumnya.
		if err := zeroTensorBlockStorage(pooled, bytes); err != nil {
			a.mu.Lock()
			a.tensorLeased--
			a.mu.Unlock()
			_ = destroyTensorBlock(pooled.tensor, pooled.res)
			return nil, err
		}
		return pooled, nil
	}
	if a.cfg.MaxBlocks > 0 && a.used+a.tensorLeased+a.tensorPooled+1 > a.cfg.MaxBlocks {
		a.mu.Unlock()
		return nil, fmt.Errorf("%w: KV block limit exceeded (%d/%d)", errs.ErrResourceExhausted, a.used+a.tensorLeased+a.tensorPooled+1, a.cfg.MaxBlocks)
	}
	a.mu.Unlock()

	// Budget reserve tidak boleh sambil memegang a.mu: Reserve dapat
	// memblokir pada policy queue dan Release membutuhkan a.mu.
	var res *memory.Reservation
	if a.budget != nil && bytes > 0 {
		granted, err := a.budget.Reserve(ctx, a.cfg.Category, bytes)
		if err != nil {
			return nil, err
		}
		if !granted.Satisfied() || granted.Bytes() != bytes {
			grantBytes, requested := granted.Bytes(), granted.Requested()
			_ = granted.Release()
			return nil, fmt.Errorf("%w: KV block budget grant %d of %d bytes", memory.ErrMemoryLimit, grantBytes, requested)
		}
		res = granted
	}
	t, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		if res != nil {
			_ = res.Release()
		}
		return nil, err
	}
	a.mu.Lock()
	if a.closed || (a.cfg.MaxBlocks > 0 && a.used+a.tensorLeased+a.tensorPooled+1 > a.cfg.MaxBlocks) {
		a.mu.Unlock()
		_ = destroyTensorBlock(t, res)
		if a.closed {
			return nil, fmt.Errorf("%w: KV block allocator is closed", errs.ErrInvalidState)
		}
		return nil, fmt.Errorf("%w: KV block limit exceeded (%d/%d)", errs.ErrResourceExhausted, a.used+a.tensorLeased+a.tensorPooled+1, a.cfg.MaxBlocks)
	}
	a.tensorLeased++
	a.mu.Unlock()
	return &TensorBlock{tensor: t, alloc: a, res: res, refs: 1}, nil
}

// TensorBlockStats mengembalikan blok tensor yang sedang lease, yang
// tertahan di pool, dan batas blok total allocator.
func (a *KVBlockAllocator) TensorBlockStats() (leased, pooled, maxBlocks int) {
	if a == nil {
		return 0, 0, 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.tensorLeased, a.tensorPooled, a.cfg.MaxBlocks
}

// Close menutup seluruh blok pooled (tensor + reservasi). Lease yang masih
// aktif tetap dimiliki peminjam; Release setelah Close menghancurkan blok
// alih-alih mem-pool-nya. Close berulang aman.
func (a *KVBlockAllocator) Close() error {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil
	}
	a.closed = true
	pooled := a.pool
	a.pool = nil
	a.tensorPooled = 0
	a.mu.Unlock()
	var firstErr error
	for _, b := range pooled {
		b.pooled = false
		if err := destroyTensorBlock(b.tensor, b.res); err != nil && firstErr == nil {
			firstErr = err
		}
		b.tensor = nil
		b.res = nil
	}
	return firstErr
}

func dimsEqual(a, b []int64) bool {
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
