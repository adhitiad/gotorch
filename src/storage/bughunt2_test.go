package storage

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regression sesi bug-hunt 2026-12-12 (R5): Close yang Release-nya gagal
// tidak boleh menghidupkan kembali handle sebagai terbuka; handle dasar
// dipertahankan hanya untuk retry Close.
type flakyReleaseStorage struct {
	releaseErrs []error
}

func (f *flakyReleaseStorage) ReadAt(p []byte, off int64) (int, error)  { return 0, nil }
func (f *flakyReleaseStorage) WriteAt(p []byte, off int64) (int, error) { return 0, nil }
func (f *flakyReleaseStorage) Size() int64                              { return 4 }
func (f *flakyReleaseStorage) Retain() (Storage, error)                 { return f, nil }
func (f *flakyReleaseStorage) Release() error {
	if len(f.releaseErrs) == 0 {
		return nil
	}
	err := f.releaseErrs[0]
	f.releaseErrs = f.releaseErrs[1:]
	return err
}

func TestResidencyFailedCloseStaysClosedButRetryable(t *testing.T) {
	boom := errors.New("release gagal")
	r := &Residency{base: &flakyReleaseStorage{releaseErrs: []error{boom}}, name: "test"}
	if err := r.Close(); !errors.Is(err, boom) {
		t.Fatalf("Close pertama err=%v, ingin boom", err)
	}
	if stats := r.Stats(); !stats.Closed {
		t.Fatalf("Stats setelah Close gagal harus Closed=true, dapat %+v", stats)
	}
	if _, err := r.Acquire(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("Acquire sesudah Close gagal err=%v, ingin ErrStorageReleased", err)
	}
	if err := r.Close(); err != nil {
		t.Fatalf("Close retry harus berhasil: %v", err)
	}
	if err := r.Close(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("Close ketiga err=%v, ingin ErrStorageReleased", err)
	}
}
