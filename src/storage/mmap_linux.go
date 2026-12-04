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

type mmapStorage struct {
	mu       sync.Mutex
	data     []byte
	refCount int32
	path     string
}

// MmapReadOnly membuka file sebagai storage read-only yang di-memory-map.
// OS dapat melakukan paging; ini adalah Fase A bantuan RAM dari SSD (read-only).
func MmapReadOnly(path string) (Storage, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: open mmap: %v", errs.ErrInvalidArgument, err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("%w: stat mmap: %v", errs.ErrInvalidArgument, err)
	}
	size := info.Size()
	if size == 0 {
		return &mmapStorage{data: nil, refCount: 1, path: path}, nil
	}
	data, err := unix.Mmap(int(f.Fd()), 0, int(size), unix.PROT_READ, unix.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("%w: mmap: %v", errs.ErrInvalidState, err)
	}
	return &mmapStorage{data: data, refCount: 1, path: path}, nil
}

func (s *mmapStorage) ReadAt(p []byte, off int64) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refCount <= 0 {
		return 0, errs.ErrStorageReleased
	}
	if off < 0 || off > int64(len(s.data)) {
		return 0, errs.ErrOutOfBounds
	}
	n := copy(p, s.data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (s *mmapStorage) WriteAt([]byte, int64) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refCount <= 0 {
		return 0, errs.ErrStorageReleased
	}
	return 0, fmt.Errorf("%w: mmap storage is read-only", errs.ErrInvalidArgument)
}

func (s *mmapStorage) Size() int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refCount <= 0 {
		return 0
	}
	return int64(len(s.data))
}

func (s *mmapStorage) Retain() (Storage, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refCount <= 0 {
		return nil, errs.ErrStorageReleased
	}
	s.refCount++
	return s, nil
}

func (s *mmapStorage) Release() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refCount <= 0 {
		return errs.ErrStorageReleased
	}
	s.refCount--
	if s.refCount > 0 {
		return nil
	}
	if len(s.data) > 0 {
		if err := unix.Munmap(s.data); err != nil {
			s.refCount = 1 // keep handle; caller can retry
			return fmt.Errorf("%w: munmap: %v", errs.ErrInvalidState, err)
		}
		s.data = nil
	}
	return nil
}
