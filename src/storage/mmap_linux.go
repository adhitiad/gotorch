//go:build linux

package storage

import (
	"fmt"
	"io"
	"os"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"golang.org/x/sys/unix"
)

type mmapAllocation struct {
	mu          sync.RWMutex
	data        []byte
	path        string
	refs        int64
	released    bool
	mappedBytes int64
}

type mmapStorage struct {
	mu         sync.RWMutex
	allocation *mmapAllocation
	base       int64 // offset di dalam allocation.data yang terlihat oleh handle
	size       int64
	released   bool
}

// MmapReadOnly membuka file sebagai storage read-only yang di-memory-map penuh.
func MmapReadOnly(path string) (Storage, error) {
	return MmapReadOnlyRegion(path, 0, -1)
}

// MmapReadOnlyRegion membuka region file read-only yang di-memory-map.
// offset dan length divalidasi; length < 0 berarti sampai akhir file.
// Offset mapping diselaraskan ke granularity halaman OS; subrange yang diminta
// diekspos sebagai storage dengan offset 0 yang logis.
func MmapReadOnlyRegion(path string, offset, length int64) (Storage, error) {
	if offset < 0 || length < -1 {
		return nil, fmt.Errorf("%w: mmap offset/length invalid", errs.ErrInvalidArgument)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: open mmap: %v", errs.ErrInvalidArgument, err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("%w: stat mmap: %v", errs.ErrInvalidArgument, err)
	}
	fileSize := info.Size()
	if fileSize < 0 {
		return nil, fmt.Errorf("%w: mmap size must be non-negative", errs.ErrInvalidArgument)
	}
	visible, err := visibleLength(fileSize, offset, length)
	if err != nil {
		return nil, err
	}
	if visible == 0 {
		statsHandleOpened()
		return &mmapStorage{allocation: &mmapAllocation{path: path, refs: 1}, size: 0}, nil
	}
	pageSize := int64(unix.Getpagesize())
	if pageSize <= 0 {
		return nil, fmt.Errorf("%w: invalid page size", errs.ErrInvalidState)
	}
	base := (offset / pageSize) * pageSize
	delta := offset - base
	mapLen := delta + visible
	if mapLen < 0 || mapLen > fileSize-base {
		return nil, fmt.Errorf("%w: mmap window out of bounds", errs.ErrOutOfBounds)
	}
	// unix.Mmap menerima int length; pada platform 64-bit ini aman setelah cek batas.
	if uint64(mapLen) > uint64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: mmap window too large", errs.ErrOutOfBounds)
	}
	data, err := unix.Mmap(int(f.Fd()), base, int(mapLen), unix.PROT_READ, unix.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("%w: mmap: %v", errs.ErrInvalidState, err)
	}
	statsHandleOpened()
	statsMappingOpened(int64(len(data)))
	return &mmapStorage{allocation: &mmapAllocation{data: data, path: path, refs: 1, mappedBytes: int64(len(data))}, base: delta, size: visible}, nil
}

func visibleLength(fileSize, offset, length int64) (int64, error) {
	if offset > fileSize {
		return 0, fmt.Errorf("%w: mmap offset beyond file size", errs.ErrOutOfBounds)
	}
	if length == -1 {
		return fileSize - offset, nil
	}
	if length < 0 {
		return 0, fmt.Errorf("%w: mmap length invalid", errs.ErrInvalidArgument)
	}
	if length > fileSize-offset {
		return 0, fmt.Errorf("%w: mmap window out of bounds", errs.ErrOutOfBounds)
	}
	return length, nil
}

func (s *mmapStorage) ReadAt(p []byte, off int64) (int, error) {
	if s == nil || off < 0 {
		return 0, errs.ErrInvalidArgument
	}
	s.mu.RLock()
	a := s.allocation
	base := s.base
	size := s.size
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return 0, errs.ErrStorageReleased
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0, errs.ErrStorageReleased
	}
	if off > size {
		return 0, io.EOF
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off == size {
		return 0, io.EOF
	}
	available := size - off
	want := int64(len(p))
	if want > available {
		want = available
	}
	start := base + off
	n := copy(p[:int(want)], a.data[start:start+want])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (s *mmapStorage) WriteAt([]byte, int64) (int, error) {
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
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0, errs.ErrStorageReleased
	}
	return 0, fmt.Errorf("%w: mmap storage is read-only", errs.ErrInvalidArgument)
}

func (s *mmapStorage) Size() int64 {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	a := s.allocation
	size := s.size
	released := s.released
	s.mu.RUnlock()
	if released || a == nil {
		return 0
	}
	a.mu.RLock()
	allReleased := a.released
	a.mu.RUnlock()
	if allReleased {
		return 0
	}
	return size
}

func (s *mmapStorage) Retain() (Storage, error) {
	if s == nil {
		return nil, errs.ErrStorageReleased
	}
	s.mu.RLock()
	a := s.allocation
	base := s.base
	size := s.size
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
	return &mmapStorage{allocation: a, base: base, size: size}, nil
}

func (s *mmapStorage) Release() error {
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
	mappedBytes := int64(len(a.data))
	if len(a.data) > 0 {
		if err := unix.Munmap(a.data); err != nil {
			a.refs = 1
			a.mu.Unlock()
			s.mu.Unlock()
			return fmt.Errorf("%w: munmap: %v", errs.ErrInvalidState, err)
		}
		a.data = nil
	}
	a.released = true
	a.mu.Unlock()
	s.released = true
	s.allocation = nil
	s.mu.Unlock()
	if mappedBytes > 0 {
		statsMappingClosed(mappedBytes)
	}
	statsHandleClosed()
	return nil
}
