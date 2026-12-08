package storage

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestMmapReadOnlyRetainReturnsIndependentHandle(t *testing.T) {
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

	h1, err := s.Retain()
	if err != nil {
		t.Fatalf("Retain h1: %v", err)
	}
	h2, err := s.Retain()
	if err != nil {
		t.Fatalf("Retain h2: %v", err)
	}
	if h1 == h2 {
		t.Fatalf("Retain harus mengembalikan handle independen; mendapat objek yang sama (%p)", h1)
	}

	if err := h1.Release(); err != nil {
		t.Fatalf("Release h1: %v", err)
	}
	// h2 harus tetap valid setelah h1 dilepas.
	got := make([]byte, len(want))
	n, err := h2.ReadAt(got, 0)
	if err != nil || n != len(want) {
		t.Fatalf("ReadAt h2 setelah Release h1 = %d, %v; want %d, nil", n, err, len(want))
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("isi h2 = %v, want %v", got, want)
	}
	if err := h2.Release(); err != nil {
		t.Fatalf("Release h2: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Release original: %v", err)
	}
	if err := s.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("double release original = %v, want ErrStorageReleased", err)
	}
}

func TestMmapReadOnlyRepeatedReleaseAndPostReleaseAccess(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(path, []byte("abc"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	s, err := MmapReadOnly(path)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnly: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	if err := s.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("double Release = %v, want ErrStorageReleased", err)
	}
	if _, err := s.Retain(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("Retain after Release = %v, want ErrStorageReleased", err)
	}
	if _, err := s.ReadAt(make([]byte, 1), 0); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("ReadAt after Release = %v, want ErrStorageReleased", err)
	}
	if _, err := s.WriteAt([]byte{1}, 0); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("WriteAt after Release = %v, want ErrStorageReleased", err)
	}
}

func TestMmapReadOnlyConcurrentReadAndRetainRelease(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	want := bytes.Repeat([]byte{7, 8, 9, 10}, 1024)
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	base, err := MmapReadOnly(path)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnly: %v", err)
	}
	defer base.Release()

	const workers = 16
	start := make(chan struct{})
	errsCh := make(chan error, workers*2)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			h, err := base.Retain()
			if err != nil {
				errsCh <- err
				return
			}
			buf := make([]byte, 32)
			off := int64((i * 32) % len(want))
			n, err := h.ReadAt(buf, off)
			if err != nil && !errors.Is(err, io.EOF) {
				errsCh <- err
			} else if n != len(buf) {
				errsCh <- io.ErrUnexpectedEOF
			} else if !bytes.Equal(buf, want[off:off+int64(len(buf))]) {
				errsCh <- errors.New("mmap read mismatch")
			}
			if err := h.Release(); err != nil {
				errsCh <- err
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		t.Error(err)
	}
}

func TestMmapReadOnlyConcurrentReadDuringFinalRelease(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	want := bytes.Repeat([]byte{1, 2, 3, 4}, 4096)
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	for iter := 0; iter < 50; iter++ {
		s, err := MmapReadOnly(path)
		if err != nil {
			if errors.Is(err, errs.ErrUnsupportedBackend) {
				t.Skipf("mmap unsupported: %v", err)
			}
			t.Fatalf("MmapReadOnly: %v", err)
		}
		h, err := s.Retain()
		if err != nil {
			t.Fatalf("Retain: %v", err)
		}
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			buf := make([]byte, 16)
			_, _ = h.ReadAt(buf, 0) // boleh sukses atau released tergantung ordering
		}()
		go func() {
			defer wg.Done()
			_ = s.Release()
		}()
		wg.Wait()
		// h masih retained oleh test; harus masih bisa dibaca.
		buf := make([]byte, 16)
		n, err := h.ReadAt(buf, 0)
		if err != nil || n != len(buf) || !bytes.Equal(buf, want[:16]) {
			t.Fatalf("iter %d: ReadAt retained handle = n=%d err=%v", iter, n, err)
		}
		if err := h.Release(); err != nil {
			t.Fatalf("iter %d: Release h: %v", iter, err)
		}
	}
}

func TestMmapReadOnlyEmptyFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "empty.bin")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	s, err := MmapReadOnly(path)
	if err != nil {
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("mmap unsupported: %v", err)
		}
		t.Fatalf("MmapReadOnly: %v", err)
	}
	if s.Size() != 0 {
		t.Fatalf("Size=%d want 0", s.Size())
	}
	n, err := s.ReadAt(make([]byte, 1), 0)
	if n != 0 || !errors.Is(err, io.EOF) {
		t.Fatalf("ReadAt empty = n=%d err=%v want EOF", n, err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
}
