package data

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// LimitedSource membungkus Source dan menolak record setelah maxRecords.
// maxRecords <= 0 berarti tanpa batas tambahan.
type LimitedSource struct {
	src  Source
	max  int64
	seen int64
}

// NewLimitedSource membentuk source dengan batas jumlah record.
func NewLimitedSource(src Source, maxRecords int64) (*LimitedSource, error) {
	if isNil(src) {
		return nil, fmt.Errorf("%w: nil source", errs.ErrInvalidArgument)
	}
	if maxRecords < 0 {
		return nil, fmt.Errorf("%w: negative max records %d", errs.ErrInvalidArgument, maxRecords)
	}
	return &LimitedSource{src: src, max: maxRecords}, nil
}

// Next mengembalikan record berikutnya atau error bila batas terlampaui.
func (s *LimitedSource) Next(ctx context.Context) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if s == nil || isNil(s.src) {
		return Sample{}, fmt.Errorf("%w: nil source", errs.ErrInvalidState)
	}
	if s.max > 0 && s.seen >= s.max {
		return Sample{}, fmt.Errorf("%w: record count exceeds limit %d", errs.ErrInvalidArgument, s.max)
	}
	sample, err := s.src.Next(ctx)
	if err != nil {
		return Sample{}, err
	}
	s.seen++
	return sample, nil
}

// Close menutup source di balik wrapper.
func (s *LimitedSource) Close() error {
	if s == nil || isNil(s.src) {
		return nil
	}
	return s.src.Close()
}

// ApplyToImageDecode mengembalikan salinan opsi decode gambar dengan batas
// manifest bila lebih ketat. Nilai nol pada limits tidak mengubah opsi.
func (l DatasetLimits) ApplyToImageDecode(opts ImageDecodeOptions) ImageDecodeOptions {
	out := opts
	if l.MaxImagePixels > 0 {
		if out.MaxPixels == 0 || l.MaxImagePixels < out.MaxPixels {
			out.MaxPixels = l.MaxImagePixels
		}
	}
	if l.MaxImageDimension > 0 {
		if out.MaxWidth == 0 || l.MaxImageDimension < out.MaxWidth {
			out.MaxWidth = l.MaxImageDimension
		}
		if out.MaxHeight == 0 || l.MaxImageDimension < out.MaxHeight {
			out.MaxHeight = l.MaxImageDimension
		}
	}
	if l.MaxCompressedBytes > 0 {
		if out.MaxBytes == 0 || l.MaxCompressedBytes < out.MaxBytes {
			out.MaxBytes = l.MaxCompressedBytes
		}
	}
	return out
}

// EnforceRecordLimit mengembalikan error bila count melebihi batas.
func (l DatasetLimits) EnforceRecordLimit(count int64) error {
	if l.MaxRecords > 0 && count > l.MaxRecords {
		return fmt.Errorf("%w: record count %d exceeds limit %d", errs.ErrInvalidArgument, count, l.MaxRecords)
	}
	return nil
}

// ValidateManifestRecords memverifikasi jumlah record total manifest terhadap limit.
func (m DatasetManifest) ValidateRecordLimits(totalRecords int64) error {
	if totalRecords < 0 {
		return fmt.Errorf("%w: negative record count %d", errs.ErrInvalidArgument, totalRecords)
	}
	if err := m.Limits.EnforceRecordLimit(totalRecords); err != nil {
		return err
	}
	return nil
}

// ReadManifestFromObjectStore adalah helper membaca manifest dari object store.
func ReadManifestFromObjectStore(ctx context.Context, store ObjectStore, key string, maxBytes int64) (DatasetManifest, error) {
	if err := checkContext(ctx); err != nil {
		return DatasetManifest{}, err
	}
	if isNil(store) {
		return DatasetManifest{}, fmt.Errorf("%w: nil object store", errs.ErrInvalidArgument)
	}
	rc, err := store.Open(ctx, key)
	if err != nil {
		return DatasetManifest{}, err
	}
	if rc == nil {
		return DatasetManifest{}, fmt.Errorf("%w: object store returned nil reader for %q", errs.ErrInvalidState, key)
	}
	defer rc.Close()
	return ReadManifest(rc, maxBytes)
}

// EnsureManifestTrusted mengevaluasi trust policy manifest sebagai guard eksplisit.
func EnsureManifestTrusted(m DatasetManifest) error {
	if err := m.Validate(); err != nil {
		return err
	}
	// Validate() already evaluates trust policy; this helper makes intent explicit.
	return nil
}

// CountSourceRecords membaca source sampai EOF dan mengembalikan jumlah record.
// Ia berhenti lebih awal dengan error saat melebihi maxRecords (>0).
func CountSourceRecords(ctx context.Context, src Source, maxRecords int64) (int64, error) {
	if isNil(src) {
		return 0, fmt.Errorf("%w: nil source", errs.ErrInvalidArgument)
	}
	if maxRecords < 0 {
		return 0, fmt.Errorf("%w: negative max records %d", errs.ErrInvalidArgument, maxRecords)
	}
	var n int64
	for {
		if err := checkContext(ctx); err != nil {
			return n, err
		}
		_, err := src.Next(ctx)
		if err == io.EOF {
			return n, nil
		}
		if err != nil {
			return n, err
		}
		n++
		if maxRecords > 0 && n > maxRecords {
			return n, fmt.Errorf("%w: record count exceeds limit %d", errs.ErrInvalidArgument, maxRecords)
		}
	}
}
