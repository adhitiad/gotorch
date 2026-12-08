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

var (
	modkernel32       = windows.NewLazySystemDLL("kernel32.dll")
	procGetSystemInfo = modkernel32.NewProc("GetSystemInfo")
)

type systemInfo struct {
	ProcessorArchitecture     uint16
	Reserved                  uint16
	PageSize                  uint32
	MinimumApplicationAddress uintptr
	MaximumApplicationAddress uintptr
	ActiveProcessorMask       uintptr
	NumberOfProcessors        uint32
	ProcessorType             uint32
	AllocationGranularity     uint32
	ProcessorLevel            uint16
	ProcessorRevision         uint16
}

func allocationGranularity() int64 {
	var si systemInfo
	_, _, _ = procGetSystemInfo.Call(uintptr(unsafe.Pointer(&si)))
	if si.AllocationGranularity == 0 {
		return 65536
	}
	return int64(si.AllocationGranularity)
}

func uintptrToPointer(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

type mmapAllocation struct {
	mu          sync.RWMutex
	data        []byte
	handle      windows.Handle
	mapHandle   windows.Handle
	viewAddr    uintptr
	path        string
	refs        int64
	released    bool
	mappedBytes int64
}

type mmapStorage struct {
	mu         sync.RWMutex
	allocation *mmapAllocation
	base       int64
	size       int64
	released   bool
}

// MmapReadOnly membuka file sebagai storage read-only yang di-memory-map penuh.
func MmapReadOnly(path string) (Storage, error) {
	return MmapReadOnlyRegion(path, 0, -1)
}

// MmapReadOnlyRegion membuka region file read-only yang di-memory-map.
// offset dan length divalidasi; length < 0 berarti sampai akhir file.
// Offset mapping diselaraskan ke granularity alokasi Windows; subrange yang
// diminta diekspos sebagai storage dengan offset 0 yang logis.
func MmapReadOnlyRegion(path string, offset, length int64) (Storage, error) {
	if offset < 0 || length < -1 {
		return nil, fmt.Errorf("%w: mmap offset/length invalid", errs.ErrInvalidArgument)
	}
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
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: mmap size: %v", errs.ErrInvalidState, err)
	}
	fileSize := int64(fi.FileSizeHigh)<<32 | int64(fi.FileSizeLow)
	if fileSize < 0 {
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: mmap size must be non-negative", errs.ErrInvalidState)
	}
	visible, err := visibleLength(fileSize, offset, length)
	if err != nil {
		_ = windows.CloseHandle(h)
		return nil, err
	}
	if visible == 0 {
		_ = windows.CloseHandle(h)
		statsHandleOpened()
		return &mmapStorage{allocation: &mmapAllocation{path: path, refs: 1}, size: 0}, nil
	}
	gran := allocationGranularity()
	if gran <= 0 {
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: invalid allocation granularity", errs.ErrInvalidState)
	}
	base := (offset / gran) * gran
	delta := offset - base
	mapLen := delta + visible
	if mapLen < 0 || mapLen > fileSize-base {
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: mmap window out of bounds", errs.ErrOutOfBounds)
	}
	mh, err := windows.CreateFileMapping(h, nil, windows.PAGE_READONLY, 0, 0, nil)
	if err != nil {
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: CreateFileMapping: %v", errs.ErrInvalidState, err)
	}
	offLow := uint32(uint64(base) & 0xFFFFFFFF)
	offHigh := uint32(uint64(base) >> 32)
	addr, err := windows.MapViewOfFile(mh, windows.FILE_MAP_READ, offHigh, offLow, uintptr(mapLen))
	if err != nil {
		_ = windows.CloseHandle(mh)
		_ = windows.CloseHandle(h)
		return nil, fmt.Errorf("%w: MapViewOfFile: %v", errs.ErrInvalidState, err)
	}
	// Konversi uintptr hasil syscall ke pointer dibatasi pada boundary OS.
	data := unsafe.Slice((*byte)(uintptrToPointer(addr)), int(mapLen))
	statsHandleOpened()
	statsMappingOpened(int64(len(data)))
	return &mmapStorage{allocation: &mmapAllocation{
		data:        data,
		handle:      h,
		mapHandle:   mh,
		viewAddr:    addr,
		path:        path,
		refs:        1,
		mappedBytes: int64(len(data)),
	}, base: delta, size: visible}, nil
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
	if a.refs == 1 {
		a.refs = 0
	}
	if a.refs != 0 {
		a.mu.Unlock()
		s.mu.Unlock()
		return errs.ErrInvalidState
	}
	if a.viewAddr != 0 {
		mb := a.mappedBytes
		if err := windows.UnmapViewOfFile(a.viewAddr); err != nil {
			a.refs = 1
			a.mu.Unlock()
			s.mu.Unlock()
			return fmt.Errorf("%w: UnmapViewOfFile: %v", errs.ErrInvalidState, err)
		}
		a.viewAddr = 0
		a.data = nil
		a.mappedBytes = 0
		if mb > 0 {
			statsMappingClosed(mb)
		}
	}
	var firstErr error
	if a.mapHandle != 0 {
		if err := windows.CloseHandle(a.mapHandle); err != nil {
			firstErr = fmt.Errorf("%w: CloseHandle(map): %v", errs.ErrInvalidState, err)
		} else {
			a.mapHandle = 0
		}
	}
	if a.handle != 0 {
		if err := windows.CloseHandle(a.handle); err != nil {
			if firstErr == nil {
				firstErr = fmt.Errorf("%w: CloseHandle(file): %v", errs.ErrInvalidState, err)
			}
		} else {
			a.handle = 0
		}
	}
	if firstErr != nil {
		a.mu.Unlock()
		s.mu.Unlock()
		return firstErr
	}
	a.released = true
	a.mu.Unlock()
	s.released = true
	s.allocation = nil
	s.mu.Unlock()
	statsHandleClosed()
	return nil
}
