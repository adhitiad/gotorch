package gpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Akses borrowed (zero-copy) ke byte buffer device referensi.
//
// Slice yang dipinjam hanya valid selama panggilan callback: tidak
// boleh disimpan, di-retain, atau dipakai setelah callback kembali.
// Selama borrow aktif, Close/Release handle mana pun yang berbagi
// allocation yang sama terblokir sampai borrow selesai — storage
// tidak pernah dilepas atau dipakai ulang di bawah borrow yang
// masih hidup. Callback tidak boleh memanggil Close/Release/Retain
// pada handle yang sama (Close akan menunggu borrow yang sedang
// berjalan dan dengan demikian deadlock dari dalam callback).

var _ accelerator.BorrowedBuffer = (*DeviceTensor)(nil)

// WithBytes meminjam byte buffer secara read-only selama fn berjalan
// tanpa menyalin. Kelas kepemilikan: borrowed — pemanggil tidak
// pernah memiliki slice, dan lifetime-nya berakhir saat fn kembali.
func (b *DeviceTensor) WithBytes(ctx context.Context, fn func([]byte) error) error {
	return b.withBytes(ctx, false, fn)
}

// WithBytesMut meminjam byte buffer untuk baca-tulis secara eksklusif
// terhadap borrow lain pada allocation yang sama selama fn berjalan
// tanpa menyalin. Kelas kepemilikan: borrowed (mutasi terlihat oleh
// semua handle yang berbagi allocation setelah fn kembali).
func (b *DeviceTensor) WithBytesMut(ctx context.Context, fn func([]byte) error) error {
	return b.withBytes(ctx, true, fn)
}

func (b *DeviceTensor) withBytes(ctx context.Context, mutate bool, fn func([]byte) error) error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	if fn == nil {
		return fmt.Errorf("%w: borrow callback is required", errs.ErrInvalidArgument)
	}
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.closed || b.alloc == nil || b.owner == nil {
		return fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
	}
	if mutate {
		b.alloc.mu.Lock()
		defer b.alloc.mu.Unlock()
	} else {
		b.alloc.mu.RLock()
		defer b.alloc.mu.RUnlock()
	}
	if int64(len(b.alloc.data)) != b.descriptor.Bytes {
		return fmt.Errorf("%w: gpu buffer byte count changed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fn(b.alloc.data)
}

// borrowedSet adalah hasil borrowBuffers: slice pinjam untuk tiap
// input baca (urutan sama) dan slice tulis output (nil bila write
// nil). done harus dipanggil tepat sekali (biasanya via defer).
type borrowedSet struct {
	readData  [][]byte
	writeData []byte
	done      func()
}

// borrowBuffers meminjam beberapa buffer sekaligus untuk satu kernel:
// kunci handle (RLock) lalu kunci allocation (RLock untuk input,
// Lock untuk output). Allocation yang sama yang muncul sebagai input
// dan output dideduplikasi menjadi satu kunci tulis. Kunci allocation
// diambil dalam urutan ID allocation yang monoton (bukan urutan
// argumen) sehingga dua kernel konkuren dengan peran handle tertukar
// tidak dapat deadlock silang. Urutan kunci global paket ini tetap
// DeviceTensor.mu lalu alloc.mu, dan borrow tidak pernah bersarang.
// done hanya melepas kunci yang benar-benar sudah diambil, sehingga
// jalur error di tengah jalan aman.
func borrowBuffers(ctx context.Context, reads []*DeviceTensor, write *DeviceTensor) (*borrowedSet, error) {
	if isNilValue(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for _, h := range reads {
		if h == nil {
			return nil, fmt.Errorf("%w: borrow read buffer is nil", errs.ErrInvalidArgument)
		}
	}
	if len(reads) == 0 && write == nil {
		return nil, fmt.Errorf("%w: borrow requires at least one buffer", errs.ErrInvalidArgument)
	}
	// Validasi allocation/owner sebelum kunci apa pun diambil.
	handles := make([]*DeviceTensor, 0, len(reads)+1)
	containsHandle := func(h *DeviceTensor) bool {
		for _, seen := range handles {
			if seen == h {
				return true
			}
		}
		return false
	}
	for _, h := range reads {
		if h.alloc == nil || h.owner == nil {
			return nil, fmt.Errorf("%w: gpu buffer is closed or has no owner", errs.ErrInvalidState)
		}
		if !containsHandle(h) {
			handles = append(handles, h)
		}
	}
	if write != nil {
		if write.alloc == nil || write.owner == nil {
			return nil, fmt.Errorf("%w: gpu buffer is closed or has no owner", errs.ErrInvalidState)
		}
		if !containsHandle(write) {
			handles = append(handles, write)
		}
	}
	type allocLock struct {
		alloc *deviceTensorAlloc
		write bool
	}
	var locks []allocLock
	remember := func(h *DeviceTensor, asWrite bool) {
		for i := range locks {
			if locks[i].alloc == h.alloc {
				if asWrite {
					locks[i].write = true
				}
				return
			}
		}
		locks = append(locks, allocLock{alloc: h.alloc, write: asWrite})
	}
	for _, h := range reads {
		remember(h, false)
	}
	if write != nil {
		remember(write, true)
	}
	sort.SliceStable(locks, func(i, j int) bool { return locks[i].alloc.id < locks[j].alloc.id })
	var lockedHandles []*DeviceTensor
	lockedAllocs := 0
	done := func() {
		for i := lockedAllocs - 1; i >= 0; i-- {
			if locks[i].write {
				locks[i].alloc.mu.Unlock()
			} else {
				locks[i].alloc.mu.RUnlock()
			}
		}
		for i := len(lockedHandles) - 1; i >= 0; i-- {
			lockedHandles[i].mu.RUnlock()
		}
	}
	for _, h := range handles {
		h.mu.RLock()
		lockedHandles = append(lockedHandles, h)
		if h.closed {
			done()
			return nil, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
		}
	}
	for i, l := range locks {
		if l.write {
			l.alloc.mu.Lock()
		} else {
			l.alloc.mu.RLock()
		}
		lockedAllocs = i + 1
	}
	if err := ctx.Err(); err != nil {
		done()
		return nil, err
	}
	set := &borrowedSet{done: done}
	for _, h := range reads {
		set.readData = append(set.readData, h.alloc.data)
	}
	if write != nil {
		set.writeData = write.alloc.data
	}
	return set, nil
}

// putDeviceFloat menulis satu elemen float langsung ke slice pinjaman
// tanpa alokasi perantara. Pemanggil wajib sudah memvalidasi batas
// melalui bentuk dan ukuran buffer.
func putDeviceFloat(data []byte, computeDType dtype.DType, linear int64, value float64) error {
	switch computeDType {
	case dtype.Float32:
		if linear < 0 || linear >= int64(len(data))/4 || int(linear)*4+4 > len(data) {
			return errs.ErrOutOfBounds
		}
		binary.LittleEndian.PutUint32(data[int(linear)*4:], math.Float32bits(float32(value)))
		return nil
	case dtype.Float64:
		if linear < 0 || linear >= int64(len(data))/8 || int(linear)*8+8 > len(data) {
			return errs.ErrOutOfBounds
		}
		binary.LittleEndian.PutUint64(data[int(linear)*8:], math.Float64bits(value))
		return nil
	default:
		return fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, computeDType)
	}
}
