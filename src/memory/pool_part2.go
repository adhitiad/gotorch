package memory

import (
	"io"
	"reflect"

	"github.com/adhitiad/gotorch/src/errs"
)

// WriteAt mengikuti semantik io.WriterAt dan menyalin data ke alokasi.
func (s *poolStorage) WriteAt(p []byte, off int64) (int, error) {
	if s == nil || off < 0 {
		return 0, errs.ErrInvalidArgument
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.released || s.allocation == nil {
		return 0, errs.ErrStorageReleased
	}
	a := s.allocation
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.released {
		return 0, errs.ErrStorageReleased
	}
	if off > a.size {
		return 0, io.ErrShortWrite
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off == a.size {
		return 0, io.ErrShortWrite
	}
	n := copy(a.data[int(off):], p)
	if n != len(p) {
		return n, io.ErrShortWrite
	}
	return n, nil
}

func (p *Pool) release(a *poolAllocation) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.activeBytes -= a.size
	p.activeBuffers--
	p.releases++
	limit := p.config.MaxCachedBytes
	overLimit := limit > 0 && (a.size > limit || a.size > limit-p.cachedBytes)
	if p.closed || overLimit {
		p.allocatedBytes -= a.size
		a.data = nil
		return
	}
	p.cached[a.size] = append(p.cached[a.size], a)
	p.cachedBytes += a.size
	p.cachedBuffers++
}

func nilLike(value any) bool {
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
