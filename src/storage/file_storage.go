package storage

import (
	"context"
	"fmt"
	"io"
	"os"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

type fileAllocation struct {
	mu       sync.RWMutex
	file     *os.File
	size     int64
	path     string
	refs     int64
	released bool
}

type fileStorage struct {
	mu         sync.RWMutex
	allocation *fileAllocation
	released   bool
}

// OpenFileReadOnly membuka file sebagai storage read-only berbasis ReadAt.
// Ini adalah fallback portabel ketika mmap tidak tersedia atau tidak dipilih.
func OpenFileReadOnly(path string) (Storage, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: open file storage: %v", errs.ErrInvalidArgument, err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("%w: stat file storage: %v", errs.ErrInvalidArgument, err)
	}
	size := info.Size()
	if size < 0 {
		_ = f.Close()
		return nil, fmt.Errorf("%w: file size must be non-negative", errs.ErrInvalidArgument)
	}
	statsHandleOpened()
	return &fileStorage{allocation: &fileAllocation{file: f, size: size, path: path, refs: 1}}, nil
}

// OpenReadOnly mencoba mmap read-only; jika mmap gagal, fallback ke file
// ReadAt storage. Ini menjaga path tetap portabel tanpa kode mmap spesifik format.
func OpenReadOnly(path string) (Storage, error) {
	s, err := MmapReadOnly(path)
	if err == nil {
		return s, nil
	}
	fs, ferr := OpenFileReadOnly(path)
	if ferr == nil {
		return fs, nil
	}
	// Kembalikan error mmap asli jika fallback juga gagal.
	return nil, err
}

func (s *fileStorage) ReadAt(p []byte, off int64) (int, error) {
	if s == nil || off < 0 {
		return 0, errs.ErrInvalidArgument
	}
	s.mu.RLock()
	a := s.allocation
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return 0, errs.ErrStorageReleased
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released || a.file == nil {
		return 0, errs.ErrStorageReleased
	}
	if off > a.size {
		return 0, io.EOF
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off == a.size {
		return 0, io.EOF
	}
	want := int64(len(p))
	available := a.size - off
	if want > available {
		want = available
	}
	n, err := a.file.ReadAt(p[:int(want)], off)
	if err != nil && err != io.EOF {
		return n, err
	}
	if n < len(p) {
		if err == io.EOF {
			return n, io.EOF
		}
		return n, io.EOF
	}
	return n, nil
}

func (s *fileStorage) WriteAt([]byte, int64) (int, error) {
	if s == nil {
		return 0, errs.ErrStorageReleased
	}
	s.mu.RLock()
	a := s.allocation
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return 0, errs.ErrStorageReleased
	}
	return 0, fmt.Errorf("%w: file storage is read-only", errs.ErrInvalidArgument)
}

func (s *fileStorage) Size() int64 {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	a := s.allocation
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return 0
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0
	}
	return a.size
}

func (s *fileStorage) Retain() (Storage, error) {
	if s == nil {
		return nil, errs.ErrStorageReleased
	}
	s.mu.RLock()
	a := s.allocation
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return nil, errs.ErrStorageReleased
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.released || a.refs <= 0 {
		return nil, errs.ErrStorageReleased
	}
	if a.refs == maxInt64 {
		return nil, errs.ErrShapeOverflow
	}
	a.refs++
	statsHandleOpened()
	return &fileStorage{allocation: a}, nil
}

func (s *fileStorage) Release() error {
	if s == nil {
		return errs.ErrStorageReleased
	}
	s.mu.Lock()
	if s.released || s.allocation == nil {
		s.mu.Unlock()
		return errs.ErrStorageReleased
	}
	a := s.allocation
	a.mu.Lock()
	if a.released {
		a.mu.Unlock()
		s.mu.Unlock()
		return errs.ErrInvalidState
	}
	if a.refs > 1 {
		a.refs--
		a.mu.Unlock()
		s.released = true
		s.allocation = nil
		s.mu.Unlock()
		statsHandleClosed()
		return nil
	}
	if a.refs == 0 {
		a.mu.Unlock()
		s.mu.Unlock()
		return errs.ErrInvalidState
	}
	a.refs = 0
	var err error
	if a.file != nil {
		err = a.file.Close()
		a.file = nil
	}
	if err != nil {
		a.refs = 1
		a.mu.Unlock()
		s.mu.Unlock()
		return fmt.Errorf("%w: close file storage: %v", errs.ErrInvalidState, err)
	}
	a.released = true
	a.mu.Unlock()
	s.released = true
	s.allocation = nil
	s.mu.Unlock()
	statsHandleClosed()
	return nil
}

// OpenReadOnlyStorage membuka path sebagai storage read-only dengan opsi mmap.
// Ini helper agar caller tidak perlu kode mmap spesifik format.
func OpenReadOnlyStorage(ctx context.Context, path string, preferMmap bool) (Storage, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if preferMmap {
		return OpenReadOnly(path)
	}
	return OpenFileReadOnly(path)
}
