//go:build windows

package storage

import (
	"fmt"
	"io"
	"sync"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
	"golang.org/x/sys/windows"
)

type mmapStorage struct {
	mu        sync.Mutex
	data      []byte
	handle    windows.Handle
	mapHandle windows.Handle
	refCount  int32
	path      string
}

// MmapReadOnly membuka file sebagai storage read-only yang di-memory-map.
// OS dapat melakukan paging; ini adalah Fase A bantuan RAM dari SSD (read-only).
func MmapReadOnly(path string) (Storage, error) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, fmt.Errorf("%w: mmap path: %v", errs.ErrInvalidArgument, err)
	}
	h, err := windows.CreateFile(p, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, windows.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return nil, fmt.Errorf("%w: open mmap: %v", errs.ErrInvalidArgument, err)
	}
	var fi windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(h, &fi); err != nil {
		windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: mmap size: %v", errs.ErrInvalidState, err)
	}
	size := int64(fi.FileSizeHigh)<<32 | int64(fi.FileSizeLow)
	if size == 0 {
		windows.CloseHandle(h)
		return &mmapStorage{refCount: 1, path: path}, nil
	}
	mh, err := windows.CreateFileMapping(h, nil, windows.PAGE_READONLY, 0, 0, nil)
	if err != nil {
		windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: CreateFileMapping: %v", errs.ErrInvalidState, err)
	}
	addr, err := windows.MapViewOfFile(mh, windows.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		windows.CloseHandle(mh)
		windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: MapViewOfFile: %v", errs.ErrInvalidState, err)
	}
	data := unsafe.Slice((*byte)(uintptrToPointer(addr)), int(size))
	return &mmapStorage{data: data, handle: h, mapHandle: mh, refCount: 1, path: path}, nil
}

func uintptrToPointer(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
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
	var firstErr error
	if len(s.data) > 0 {
		if err := windows.UnmapViewOfFile(uintptr(unsafe.Pointer(&s.data[0]))); err != nil {
			firstErr = fmt.Errorf("%w: UnmapViewOfFile: %v", errs.ErrInvalidState, err)
		}
		s.data = nil
	}
	if s.mapHandle != 0 {
		if err := windows.CloseHandle(s.mapHandle); err != nil && firstErr == nil {
			firstErr = fmt.Errorf("%w: CloseHandle(map): %v", errs.ErrInvalidState, err)
		}
		s.mapHandle = 0
	}
	if s.handle != 0 {
		if err := windows.CloseHandle(s.handle); err != nil && firstErr == nil {
			firstErr = fmt.Errorf("%w: CloseHandle(file): %v", errs.ErrInvalidState, err)
		}
		s.handle = 0
	}
	if firstErr != nil {
		s.refCount = 1
		return firstErr
	}
	return nil
}
