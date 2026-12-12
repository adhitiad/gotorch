package storage

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Residency adalah pemilik storage immutable (mis. bobot model ter-map).
// Acquire mengembalikan handle Storage independen untuk pemakai/session.
type Residency struct {
	mu       sync.Mutex
	base     Storage
	name     string
	closed   bool
	closing  bool
	acquired int64
}

// NewResidency membuat residency dan mengambil kepemilikan handle storage awal.
func NewResidency(name string, s Storage) (*Residency, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: residency storage is nil", errs.ErrInvalidArgument)
	}
	return &Residency{base: s, name: name}, nil
}

// OpenResidency membuka file read-only (mmap bila diminta/tersedia, fallback
// ke file ReadAt) dan mengembalikannya sebagai residency.
func OpenResidency(ctx context.Context, path string, preferMmap bool) (*Residency, error) {
	s, err := OpenReadOnlyStorage(ctx, path, preferMmap)
	if err != nil {
		return nil, err
	}
	r, err := NewResidency(path, s)
	if err != nil {
		_ = s.Release()
		return nil, err
	}
	return r, nil
}

// Acquire mengembalikan handle storage independen. Caller wajib Release handle itu.
func (r *Residency) Acquire() (Storage, error) {
	if r == nil {
		return nil, errs.ErrStorageReleased
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.base == nil {
		return nil, errs.ErrStorageReleased
	}
	s, err := r.base.Retain()
	if err != nil {
		return nil, err
	}
	r.acquired++
	return s, nil
}

// Close melepas handle dasar residency. Handle yang sudah di-Acquire tetap
// valid sampai dilepas oleh pemiliknya masing-masing. Bila Release gagal,
// handle dasar dipertahankan khusus untuk retry Close (status tetap
// closed sehingga Acquire tetap ditolak — handle mati tidak pernah
// dihidupkan kembali); Close berikutnya mencoba Release lagi.
func (r *Residency) Close() error {
	if r == nil {
		return errs.ErrStorageReleased
	}
	r.mu.Lock()
	if r.base == nil {
		r.mu.Unlock()
		return errs.ErrStorageReleased
	}
	if r.closing {
		r.mu.Unlock()
		return fmt.Errorf("%w: residency close already in progress", errs.ErrInvalidState)
	}
	r.closing = true
	r.closed = true
	s := r.base
	r.mu.Unlock()
	err := s.Release()
	r.mu.Lock()
	r.closing = false
	if err == nil && r.base == s {
		r.base = nil
	}
	r.mu.Unlock()
	return err
}

// Name mengembalikan nama/path sumber.
func (r *Residency) Name() string {
	if r == nil {
		return ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.name
}

// Stats mengembalikan snapshot sederhana residency.
func (r *Residency) Stats() ResidencyStats {
	if r == nil {
		return ResidencyStats{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	size := int64(0)
	if r.base != nil {
		size = r.base.Size()
	}
	return ResidencyStats{Name: r.name, Closed: r.closed, AcquiredHandles: r.acquired, Size: size}
}

// ResidencyStats adalah snapshot observability residency.
type ResidencyStats struct {
	Name            string `json:"name"`
	Closed          bool   `json:"closed"`
	AcquiredHandles int64  `json:"acquired_handles"`
	Size            int64  `json:"size"`
}
