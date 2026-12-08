package storage

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestMmapReadOnly(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	want := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	s, err := MmapReadOnly(path)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnly: %v", err)
	}
	if s.Size() != int64(len(want)) {
		t.Fatalf("Size=%d want=%d", s.Size(), len(want))
	}
	got := make([]byte, len(want))
	n, err := s.ReadAt(got, 0)
	if err != nil {
		t.Fatalf("ReadAt: %v", err)
	}
	if n != len(want) || string(got) != string(want) {
		t.Fatalf("ReadAt got=%v n=%d", got, n)
	}
	if _, err := s.WriteAt([]byte{9}, 0); err == nil {
		t.Fatal("expected write error for read-only mmap")
	}
	retained, err := s.Retain()
	if err != nil {
		t.Fatalf("Retain: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Release original: %v", err)
	}
	// Handle retained harus tetap bisa dibaca setelah original dilepas.
	got2 := make([]byte, len(want))
	n, err = retained.ReadAt(got2, 0)
	if err != nil || n != len(want) || string(got2) != string(want) {
		t.Fatalf("ReadAt retained got=%v n=%d err=%v", got2, n, err)
	}
	if err := retained.Release(); err != nil {
		t.Fatalf("Release retained: %v", err)
	}
	if err := retained.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("second release err=%v want ErrStorageReleased", err)
	}
}

func TestMmapReadOnlyRegionWindow(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	want := []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	s, err := MmapReadOnlyRegion(path, 2, 5)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnlyRegion: %v", err)
	}
	defer s.Release()
	if s.Size() != 5 {
		t.Fatalf("Size=%d want 5", s.Size())
	}
	got := make([]byte, 5)
	n, err := s.ReadAt(got, 0)
	if err != nil || n != 5 {
		t.Fatalf("ReadAt=%d,%v", n, err)
	}
	if string(got) != string(want[2:7]) {
		t.Fatalf("got=%v want=%v", got, want[2:7])
	}
	// read melewati akhir window -> EOF
	buf := make([]byte, 8)
	n, err = s.ReadAt(buf, 3)
	if n != 2 || !errors.Is(err, io.EOF) {
		t.Fatalf("ReadAt tail n=%d err=%v want 2,EOF", n, err)
	}
}

func TestMmapReadOnlyRegionValidation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(path, []byte{1, 2, 3}, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	cases := []struct {
		name   string
		offset int64
		length int64
	}{
		{"neg offset", -1, 1},
		{"bad length", 0, -2},
		{"offset beyond", 4, 0},
		{"window beyond", 1, 5},
	}
	for _, tc := range cases {
		_, err := MmapReadOnlyRegion(path, tc.offset, tc.length)
		if err == nil {
			t.Fatalf("%s: expected error", tc.name)
		}
	}
}

func TestMmapReadOnlyRegionToEOF(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	want := []byte{9, 8, 7, 6}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	s, err := MmapReadOnlyRegion(path, 1, -1)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnlyRegion: %v", err)
	}
	defer s.Release()
	got := make([]byte, 3)
	n, err := s.ReadAt(got, 0)
	if err != nil || n != 3 || string(got) != string(want[1:]) {
		t.Fatalf("ReadAt n=%d err=%v got=%v", n, err, got)
	}
}
