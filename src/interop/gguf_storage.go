package interop

import (
	"context"

	"github.com/adhitiad/gotorch/src/storage"
)

// ParseGGUFFileReadOnly membuka GGUF sebagai storage read-only (mmap bila
// diminta/tersedia, fallback ke file ReadAt) tanpa kode mmap spesifik format.
// GGUFFile memiliki handle storage sendiri; residency mengelola kepemilikan
// sumber immutable agar bisa di-acquire untuk pemakai lain.
func ParseGGUFFileReadOnly(ctx context.Context, path string, limits GGUFLimits, preferMmap bool) (*GGUFFile, *storage.Residency, error) {
	if err := limits.Validate(); err != nil {
		return nil, nil, err
	}
	r, err := storage.OpenResidency(ctx, path, preferMmap)
	if err != nil {
		return nil, nil, err
	}
	h, err := r.Acquire()
	if err != nil {
		_ = r.Close()
		return nil, nil, err
	}
	parsed, err := ParseGGUF(h, limits)
	if err != nil {
		_ = h.Release()
		_ = r.Close()
		return nil, nil, err
	}
	parsed.closer = storageCloser{s: h}
	return parsed, r, nil
}

type storageCloser struct{ s storage.Storage }

func (c storageCloser) Close() error {
	if c.s == nil {
		return nil
	}
	return c.s.Release()
}
