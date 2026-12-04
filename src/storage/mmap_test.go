package storage

import (
	"errors"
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
	if _, err := s.Retain(); err != nil {
		t.Fatalf("Retain: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("final Release: %v", err)
	}
	if err := s.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("second release err=%v want ErrStorageReleased", err)
	}
}
