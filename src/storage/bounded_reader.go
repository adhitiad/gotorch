package storage

import (
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// BoundedReaderAt membatasi ReaderAt ke window [Offset, Offset+Size).
// Ini dipakai untuk akses file besar/model shard tanpa mengekspos offset liar.
type BoundedReaderAt struct {
	R      io.ReaderAt
	Offset int64
	Length int64
}

// ReadAt membaca relatif ke awal window.
func (b BoundedReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if b.R == nil || off < 0 || b.Offset < 0 || b.Length < 0 {
		return 0, fmt.Errorf("%w: bounded reader invalid", errs.ErrInvalidArgument)
	}
	if off > b.Length {
		return 0, io.EOF
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off == b.Length {
		return 0, io.EOF
	}
	available := b.Length - off
	want := int64(len(p))
	eof := false
	if want > available {
		want = available
		eof = true
	}
	base := b.Offset + off
	if base < b.Offset { // overflow
		return 0, fmt.Errorf("%w: bounded reader offset overflow", errs.ErrOutOfBounds)
	}
	n, err := b.R.ReadAt(p[:int(want)], base)
	if err != nil && err != io.EOF {
		return n, err
	}
	if int64(n) < int64(len(p)) || eof {
		// Jika underlying reader mengembalikan EOF lebih awal, pertahankan.
		if err == io.EOF {
			return n, io.EOF
		}
		if int64(n) < want {
			return n, io.EOF
		}
		return n, io.EOF
	}
	return n, nil
}

// Size mengembalikan panjang window.
func (b BoundedReaderAt) Size() int64 {
	if b.Length < 0 {
		return 0
	}
	return b.Length
}
