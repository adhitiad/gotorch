// Package storage provides ownership-aware byte storage contracts and implementations.
// The Pure Go heap allocator is suitable as the portable CPU reference allocator.
package storage

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// Storage is one independently releasable handle to a shared allocation.
// Retain must return a new independently releasable handle; Release must release
// only the caller's handle and reject a repeated release with ErrStorageReleased.
// ReadAt and WriteAt must reject use after Release and follow io.ReaderAt/io.WriterAt
// range semantics. Implementations must be safe for concurrent reads and for
// caller-coordinated writes to disjoint byte ranges.
type Storage interface {
	io.ReaderAt
	io.WriterAt
	Size() int64
	Retain() (Storage, error)
	Release() error
}

// Allocator creates storage whose initial handle belongs to the caller.
type Allocator interface {
	Allocate(context.Context, int64) (Storage, error)
}

// DirectAccess adalah antarmuka opsional (fast-path) untuk storage yang
// dapat menyerahkan byte backing-nya secara langsung, tanpa copy per
// panggilan ReadAt/WriteAt. Implementasi wajib comparable dengan ==
// (handle pointer) karena konsumen membandingkan identitas storage untuk
// penjaga aliasing.
//
// Kontrak pinjaman: slice yang dikembalikan adalah pinjaman atas alokasi
// yang sama dengan handle ini. Slice hanya berlaku selama operasi sinkron
// yang meminjamnya (mis. satu panggilan kernel compute) dan tidak boleh
// disimpan melebihi operasi itu. Pemilik wajib menjaga minimal satu handle
// atas alokasi tetap tidak dilepas selama pinjaman berlangsung, dan tidak
// boleh memanggil Release/WriteAt atas alokasi yang sama secara konkuren
// dengan pinjaman baca — itu kesalahan pemanggil, sama seperti memutasi
// input selama operasi pinjaman pada jalur ReadAt. Ok=false berarti jalur
// langsung tidak tersedia saat ini (handle sudah dilepas atau alokasi
// belum termaterialisasi); konsumen wajib jatuh ke ReadAt/WriteAt.
type DirectAccess interface {
	DirectBytes() ([]byte, bool)
}

const maxInt64 = int64(^uint64(0) >> 1)

// ValidateRange checks an offset/length pair without overflowing offset+length.
func ValidateRange(size, offset, length int64) error {
	if size < 0 || offset < 0 || length < 0 {
		return fmt.Errorf("%w: size, offset, and length must be non-negative", errs.ErrInvalidArgument)
	}
	if offset > size || length > size-offset {
		return errs.ErrOutOfBounds
	}
	return nil
}
