package storage

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestOpenResidencyAndAcquire(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "w.bin")
	want := []byte{1, 2, 3, 4}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := OpenResidency(context.Background(), path, false)
	if err != nil {
		t.Fatalf("OpenResidency: %v", err)
	}
	h1, err := r.Acquire()
	if err != nil {
		t.Fatalf("Acquire h1: %v", err)
	}
	h2, err := r.Acquire()
	if err != nil {
		t.Fatalf("Acquire h2: %v", err)
	}
	if err := r.Close(); err != nil {
		t.Fatalf("Close residency: %v", err)
	}
	if _, err := r.Acquire(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("Acquire after close: %v", err)
	}
	got := make([]byte, len(want))
	n, err := h1.ReadAt(got, 0)
	if err != nil || n != len(want) || string(got) != string(want) {
		t.Fatalf("ReadAt h1 n=%d err=%v got=%v", n, err, got)
	}
	if err := h1.Release(); err != nil {
		t.Fatalf("Release h1: %v", err)
	}
	if err := h2.Release(); err != nil {
		t.Fatalf("Release h2: %v", err)
	}
}

func TestOpenReadOnlyFallbackAndPreferMmap(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "w.bin")
	if err := os.WriteFile(path, []byte{9, 8}, 0o600); err != nil {
		t.Fatal(err)
	}
	s, err := OpenReadOnlyStorage(context.Background(), path, true)
	if err != nil {
		t.Fatalf("OpenReadOnlyStorage prefer mmap: %v", err)
	}
	if s.Size() != 2 {
		t.Fatalf("size=%d", s.Size())
	}
	_ = s.Release()
	s2, err := OpenReadOnlyStorage(context.Background(), path, false)
	if err != nil {
		t.Fatalf("OpenReadOnlyStorage no mmap: %v", err)
	}
	_ = s2.Release()
}

func TestResidencyCloseWhileHandleActiveKeepsDataReadable(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "w.bin")
	want := []byte{7, 8, 9}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := OpenResidency(context.Background(), path, true)
	if err != nil {
		t.Fatalf("OpenResidency: %v", err)
	}
	h, err := r.Acquire()
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	// Unload/residency close dulu; handle aktif harus tetap valid.
	if err := r.Close(); err != nil {
		t.Fatalf("Close residency: %v", err)
	}
	got := make([]byte, len(want))
	n, err := h.ReadAt(got, 0)
	if err != nil || n != len(want) || string(got) != string(want) {
		t.Fatalf("ReadAt active handle after residency close: n=%d err=%v got=%v", n, err, got)
	}
	if err := h.Release(); err != nil {
		t.Fatalf("Release active handle: %v", err)
	}
}
