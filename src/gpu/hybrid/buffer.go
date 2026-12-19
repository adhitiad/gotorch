package hybrid

import (
	"context"
	"fmt"
	"reflect"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// Completion mewakili pekerjaan device yang masih mereferensikan byte pinned.
// Wait wajib menunggu sampai pekerjaan benar-benar selesai (termasuk jalur
// error) sebelum mengizinkan memori dipakai ulang atau dilepas.
type Completion interface {
	Wait(ctx context.Context) error
}

// Buffer adalah lease adapter-owned atas satu rentang di slab pinned.
// Kepemilikan: owned oleh pemanggil Allocate; pemanggil wajib memanggil Close
// tepat sekali (idempoten) dan tidak boleh memakai buffer setelah Close selesai.
// Byte yang dipinjam lewat WithBytes/WithBytesMut/WithTask berkelas borrowed
// dan hanya valid selama callback atau sampai Completion selesai.
type Buffer struct {
	mu          sync.Mutex
	cond        *sync.Cond
	arena       *Arena
	slab        *slab
	start, end  int64
	descriptor  accelerator.BufferDescriptor
	closing     bool
	closed      bool
	released    bool
	releaseErr  error
	activeReads int
	activeWrite int
}

var _ accelerator.BorrowedBuffer = (*Buffer)(nil)

func newBuffer(arena *Arena, slab *slab, start, end int64, descriptor accelerator.BufferDescriptor) *Buffer {
	b := &Buffer{
		arena:      arena,
		slab:       slab,
		start:      start,
		end:        end,
		descriptor: descriptor,
	}
	b.cond = sync.NewCond(&b.mu)
	return b
}

// Descriptor mengembalikan salinan immutable descriptor buffer.
func (b *Buffer) Descriptor() accelerator.BufferDescriptor {
	if b == nil {
		return accelerator.BufferDescriptor{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.descriptor
}

// Placement mengembalikan placement eksplisit (pinned@cpu:0).
func (b *Buffer) Placement() accelerator.Placement { return b.Descriptor().Placement }

// Bytes mengembalikan ukuran logis buffer dalam byte.
func (b *Buffer) Bytes() int64 { return b.Descriptor().Bytes }

// Close menandai buffer tertutup lalu menunggu semua borrow dan tugas device
// aktif selesai sebelum mengembalikan rentang ke arena. Close konkuren pada
// handle yang sama menunggu pelepasan yang sama; pemanggilan ulang idempoten.
func (b *Buffer) Close() error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	b.mu.Lock()
	if b.released {
		err := b.releaseErr
		b.mu.Unlock()
		return err
	}
	if b.closing {
		for !b.released {
			b.cond.Wait()
		}
		err := b.releaseErr
		b.mu.Unlock()
		return err
	}
	b.closing = true
	for b.activeReads+b.activeWrite > 0 {
		b.cond.Wait()
	}
	b.closed = true
	arena, slab, start, end := b.arena, b.slab, b.start, b.end
	b.slab = nil
	b.arena = nil
	b.mu.Unlock()
	var err error
	if arena != nil && slab != nil {
		err = arena.releaseBuffer(slab, start, end, b.descriptor)
	}
	b.mu.Lock()
	b.releaseErr = err
	b.released = true
	b.cond.Broadcast()
	b.mu.Unlock()
	return err
}

func (a *Arena) releaseBuffer(s *slab, start, end int64, descriptor accelerator.BufferDescriptor) error {
	a.mu.Lock()
	toRelease, release := a.releaseLocked(s, start, end)
	a.mu.Unlock()
	var err error
	if release {
		err = releaseSlabs([]*slab{toRelease})
	}
	request := accelerator.ResourceRequest{Bytes: descriptor.Bytes, Buffers: 1}
	if rerr := a.budget.Release(request); rerr != nil && err == nil {
		err = fmt.Errorf("release pinned budget: %w", rerr)
	}
	return err
}

// WithBytes meminjam byte pinned read-only tanpa salinan selama fn berjalan.
// Kelas kepemilikan slice: borrowed. Slice tidak boleh disimpan atau dipakai
// setelah fn kembali. Close dari dalam fn akan menunggu borrow ini dan
// deadlock; itu disengaja dan didokumentasikan.
func (b *Buffer) WithBytes(ctx context.Context, fn func([]byte) error) error {
	return b.withBytes(ctx, false, fn)
}

// WithBytesMut meminjam byte pinned baca-tulis secara eksklusif terhadap
// borrow lain pada buffer yang sama.
func (b *Buffer) WithBytesMut(ctx context.Context, fn func([]byte) error) error {
	return b.withBytes(ctx, true, fn)
}

func (b *Buffer) withBytes(ctx context.Context, mutate bool, fn func([]byte) error) error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	if fn == nil {
		return fmt.Errorf("%w: borrow callback is required", errs.ErrInvalidArgument)
	}
	if err := b.beginBorrow(ctx, mutate); err != nil {
		return err
	}
	defer b.endBorrow(mutate)
	return fn(b.data())
}

// WithTask meminjam byte pinned untuk pekerjaan device. fn menerima slice
// zero-copy dan mengembalikan Completion; borrow tetap aktif sampai Wait
// selesai, lalu dilepas otomatis sehingga Close yang menunggu dapat lanjut.
// Jika fn gagal tanpa Completion, borrow dilepas segera. Bila fn
// mengembalikan Completion meskipun error, Wait tetap ditunggu demi keamanan
// masa hidup memori.
func (b *Buffer) WithTask(ctx context.Context, mutate bool, fn func([]byte) (Completion, error)) error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	if fn == nil {
		return fmt.Errorf("%w: task callback is required", errs.ErrInvalidArgument)
	}
	if isNilValue(fn) {
		return fmt.Errorf("%w: task callback is required", errs.ErrInvalidArgument)
	}
	if err := b.beginBorrow(ctx, mutate); err != nil {
		return err
	}
	defer b.endBorrow(mutate)
	completion, err := fn(b.data())
	if isNilValue(completion) {
		return err
	}
	// Memori tidak boleh dilepas karena pembatalan context pemanggil selama
	// pekerjaan device masih mereferensikannya.
	waitErr := completion.Wait(context.WithoutCancel(ctx))
	if err == nil {
		err = waitErr
	}
	return err
}

func (b *Buffer) data() []byte {
	return b.slab.data[b.start:b.end]
}

func (b *Buffer) beginBorrow(ctx context.Context, mutate bool) error {
	if isNilValue(ctx) {
		return fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	// Pembatalan context harus membangunkan penunggu Cond yang tidak bisa
	// memilih select; AfterFunc membangkitkan broadcast lalu penunggu
	// memeriksa ctx.Err pada putaran berikutnya.
	stopWake := context.AfterFunc(ctx, func() {
		b.mu.Lock()
		b.cond.Broadcast()
		b.mu.Unlock()
	})
	defer stopWake()
	for {
		if b.closed || b.closing {
			b.mu.Unlock()
			return fmt.Errorf("%w: pinned buffer is closed", errs.ErrInvalidState)
		}
		if err := ctx.Err(); err != nil {
			b.mu.Unlock()
			return err
		}
		if mutate {
			if b.activeReads == 0 && b.activeWrite == 0 {
				b.activeWrite = 1
				b.mu.Unlock()
				return nil
			}
		} else if b.activeWrite == 0 {
			b.activeReads++
			b.mu.Unlock()
			return nil
		}
		b.cond.Wait()
	}
}

func (b *Buffer) endBorrow(mutate bool) {
	b.mu.Lock()
	if mutate {
		if b.activeWrite > 0 {
			b.activeWrite--
		}
	} else if b.activeReads > 0 {
		b.activeReads--
	}
	b.cond.Broadcast()
	b.mu.Unlock()
}

func isNilValue(value any) bool {
	if value == nil {
		return true
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}
