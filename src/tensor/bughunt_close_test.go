package tensor

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/storage"
)

// Regresi D4-5: handle storage yang sudah di-release tidak boleh
// diterima konstruktor sebagai tensor kosong yang sah (ukuran
// handle released dan handle kosong sama-sama 0).
func TestNewTensorFromStorageRejectsReleasedEmptyHandle(t *testing.T) {
	handle, err := storage.NewHeapAllocator().Allocate(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.Release(); err != nil {
		t.Fatal(err)
	}
	if _, err := NewTensorFromStorage(handle, 0, dtype.Float32, 0); err == nil {
		t.Fatal("NewTensorFromStorage(released empty handle) succeeded, want rejection")
	}
}

// Regresi D4-5: Close yang gagal pada Release harus tetap terminal:
// percobaan kedua adalah no-op sukses (idempoten) dan Valid false,
// bukan zombie yang gagal selamanya.
func TestTensorCloseTerminalWhenReleaseFails(t *testing.T) {
	ten, err := NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatal(err)
	}
	handle, _, err := ten.Storage()
	if err != nil {
		t.Fatal(err)
	}
	// Lepas handle di bawah tensor agar Release milik Close gagal.
	if err := handle.Release(); err != nil {
		t.Fatal(err)
	}
	if err := ten.Close(); err == nil {
		t.Fatal("first Close with failing Release succeeded, want error")
	}
	if ten.Valid() {
		t.Fatal("tensor still Valid after failed Close, want terminal closed state")
	}
	if err := ten.Close(); err != nil {
		t.Fatalf("second Close = %v, want nil (idempotent terminal)", err)
	}
}
