package storage

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func FuzzMmapReadOnlyRegion(f *testing.F) {
	f.Add([]byte("0123456789abcdef"), int64(0), int64(4))
	f.Add([]byte("abc"), int64(1), int64(-1))
	f.Add([]byte(""), int64(0), int64(0))
	f.Fuzz(func(t *testing.T, data []byte, offset int64, length int64) {
		dir := t.TempDir()
		path := filepath.Join(dir, "f.bin")
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Skip()
		}
		s, err := MmapReadOnlyRegion(path, offset, length)
		if err != nil {
			// Error harus eksplisit, bukan panic.
			_ = err
			return
		}
		defer s.Release()
		size := s.Size()
		if size < 0 {
			t.Fatalf("negative size: %d", size)
		}
		// Baca window yang valid.
		buf := make([]byte, int(min64(size, 64)))
		n, err := s.ReadAt(buf, 0)
		if err != nil && !errors.Is(err, io.EOF) {
			t.Fatalf("ReadAt: %v", err)
		}
		if int64(n) > size {
			t.Fatalf("read too much: %d > %d", n, size)
		}
		_ = bytes.HasPrefix(data, nil)
		_ = errs.ErrInvalidArgument
	})
}

func min64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}
