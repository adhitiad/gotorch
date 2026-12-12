package gpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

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

var _ interface {
	WithBytes(ctx context.Context, fn func([]byte) error) error
	WithBytesMut(ctx context.Context, fn func([]byte) error) error
} = (*DeviceTensor)(nil)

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
// Lock untuk output) dalam urutan argumen. Allocation yang sama
// yang muncul sebagai input dan output dideduplikasi menjadi satu
// kunci tulis. Urutan kunci global paket ini tetap DeviceTensor.mu
// lalu alloc.mu, dan borrow tidak pernah bersarang.
func borrowBuffers(ctx context.Context, reads []*DeviceTensor, write *DeviceTensor) (*borrowedSet, error) {
	if isNilValue(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Dedup linier (jumlah buffer per kernel kecil) agar jalur borrow
	// tidak mengalokasikan map per panggilan.
	containsHandle := func(list []*DeviceTensor, h *DeviceTensor) bool {
		for _, seen := range list {
			if seen == h {
				return true
			}
		}
		return false
	}
	handles := make([]*DeviceTensor, 0, len(reads)+1)
	for _, h := range reads {
		if h != nil && !containsHandle(handles, h) {
			handles = append(handles, h)
		}
	}
	if write != nil && !containsHandle(handles, write) {
		handles = append(handles, write)
	}
	type allocLock struct {
		alloc *deviceTensorAlloc
		write bool
	}
	var locks []allocLock
	remember := func(h *DeviceTensor, asWrite bool) {
		if h == nil {
			return
		}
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
	var lockedHandles []*DeviceTensor
	done := func() {
		for i := len(locks) - 1; i >= 0; i-- {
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
		if h.alloc == nil || h.owner == nil {
			done()
			return nil, fmt.Errorf("%w: gpu buffer is closed or has no owner", errs.ErrInvalidState)
		}
		h.mu.RLock()
		lockedHandles = append(lockedHandles, h)
		if h.closed {
			done()
			return nil, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
		}
	}
	for _, l := range locks {
		if l.write {
			l.alloc.mu.Lock()
		} else {
			l.alloc.mu.RLock()
		}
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
	width := elementSize(computeDType)
	if width == 0 || linear < 0 || linear >= int64(len(data))/width {
		return errs.ErrOutOfBounds
	}
	offset := int(linear * width)
	if computeDType == dtype.Float32 {
		binary.LittleEndian.PutUint32(data[offset:offset+4], math.Float32bits(float32(value)))
	} else {
		binary.LittleEndian.PutUint64(data[offset:offset+8], math.Float64bits(value))
	}
	return nil
}
