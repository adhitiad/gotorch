package tensor

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// TestNewTensorFromStorageRetainLifecycle membuktikan kontrak retained-shared:
// tensor hasil konstruktor berbagi storage dengan sumbernya, menutupnya tidak
// mematikan handle sumber, dan offset menulis pada posisi yang benar.
func TestNewTensorFromStorageRetainLifecycle(t *testing.T) {
	allocator := storage.NewHeapAllocator()
	backing, err := allocator.Allocate(context.Background(), 8*8)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	// Sumber adalah handle lain atas alokasi yang sama.
	sourceHandle, err := backing.Retain()
	if err != nil {
		t.Fatalf("Retain: %v", err)
	}
	source, err := NewTensorFromStorage(sourceHandle, 0, dtype.Float64, 8)
	if err != nil {
		t.Fatalf("NewTensorFromStorage source: %v", err)
	}
	viewHandle, err := backing.Retain()
	if err != nil {
		t.Fatalf("Retain view: %v", err)
	}
	view, err := NewTensorFromStorage(viewHandle, 8, dtype.Float64, 2, 2)
	if err != nil {
		t.Fatalf("NewTensorFromStorage view: %v", err)
	}
	values := []float64{1, 2, 3, 4}
	if err := Write(view, values); err != nil {
		t.Fatalf("Write view: %v", err)
	}
	got, err := Read[float64](source)
	if err != nil {
		t.Fatalf("Read source: %v", err)
	}
	// Offset 8 byte = elemen kedua; source[1:5] harus berisi values.
	for i, want := range values {
		if got[i+1] != want {
			t.Fatalf("source[%d]=%v, want %v (full=%v)", i+1, got[i+1], want, got)
		}
	}
	if err := view.Close(); err != nil {
		t.Fatalf("Close view: %v", err)
	}
	if !source.Valid() {
		t.Fatalf("source mati setelah view ditutup; retain harus independen")
	}
	if _, err := Read[float64](source); err != nil {
		t.Fatalf("Read source setelah Close view: %v", err)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("Close source: %v", err)
	}
	if err := backing.Release(); err != nil {
		t.Fatalf("Release backing: %v", err)
	}
}

// TestNewTensorFromStorageRejectsInvalid membuktikan input tidak valid
// ditolak sebelum tensor dibuat dan kepemilikan handle tetap di pemanggil
// pada jalur error.
func TestNewTensorFromStorageRejectsInvalid(t *testing.T) {
	allocator := storage.NewHeapAllocator()
	handle, err := allocator.Allocate(context.Background(), 16)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer handle.Release()

	if _, err := NewTensorFromStorage(nil, 0, dtype.Float64, 2); err == nil {
		t.Fatalf("handle nil harus ditolak")
	}
	if _, err := NewTensorFromStorage(handle, -8, dtype.Float64, 2); err == nil {
		t.Fatalf("offset negatif harus ditolak")
	}
	if _, err := NewTensorFromStorage(handle, 8, dtype.Float64, 4); err == nil {
		t.Fatalf("span melebihi storage harus ditolak")
	}
	if _, err := NewTensorFromStorage(handle, 0, dtype.DType(250), 2); err == nil {
		t.Fatalf("dtype invalid harus ditolak")
	} else if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("dtype invalid: err=%v, want ErrUnsupportedDType", err)
	}
	if _, err := NewTensorFromStorage(handle, 0, dtype.Float64, -1); err == nil {
		t.Fatalf("dimensi negatif harus ditolak")
	}
	// Handle masih hidup setelah semua kegagalan (pemanggil tetap pemilik).
	retained, err := handle.Retain()
	if err != nil {
		t.Fatalf("Retain setelah kegagalan: %v", err)
	}
	if err := retained.Release(); err != nil {
		t.Fatalf("Release retained: %v", err)
	}
}

// TestNewTensorFromStorageScalar membuktikan rank-0 (skalar satu elemen)
// bekerja di atas storage yang lebih besar.
func TestNewTensorFromStorageScalar(t *testing.T) {
	allocator := storage.NewHeapAllocator()
	handle, err := allocator.Allocate(context.Background(), 64)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer handle.Release()
	retained, err := handle.Retain()
	if err != nil {
		t.Fatalf("Retain: %v", err)
	}
	scalar, err := NewTensorFromStorage(retained, 0, dtype.Float32)
	if err != nil {
		t.Fatalf("NewTensorFromStorage scalar: %v", err)
	}
	defer scalar.Close()
	if err := Write(scalar, []float32{2.5}); err != nil {
		t.Fatalf("Write scalar: %v", err)
	}
	got, err := Read[float32](scalar)
	if err != nil {
		t.Fatalf("Read scalar: %v", err)
	}
	if len(got) != 1 || got[0] != 2.5 {
		t.Fatalf("scalar=%v, want [2.5]", got)
	}
}
