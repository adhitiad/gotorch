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

// TestMmapLoadUnloadParallelReadStress adalah stress test terbatas (skala CI)
// untuk siklus load/unload mmap yang berulang dengan pembacaan paralel.
// Test ini sengaja dibatasi iterasinya agar tetap cepat, tetapi jauh lebih
// banyak daripada tes lifecycle dasar.
func TestMmapLoadUnloadParallelReadStress(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	// Pola deterministik 64 KiB: mudah diverifikasi di offset mana pun.
	want := make([]byte, 64<<10)
	for i := range want {
		want[i] = byte(i*31 + 7)
	}
	if err := os.WriteFile(path, want, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	before := Stats()

	const iterations = 100
	const workers = 8
	const readsPerWorker = 100

	for iter := 0; iter < iterations; iter++ {
		base, err := MmapReadOnly(path)
		if err != nil {
			if errors.Is(err, errs.ErrUnsupportedBackend) {
				t.Skipf("mmap unsupported: %v", err)
			}
			t.Fatalf("iter %d MmapReadOnly: %v", iter, err)
		}

		start := make(chan struct{})
		errsCh := make(chan error, workers*2)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				<-start
				h, err := base.Retain()
				if err != nil {
					errsCh <- err
					return
				}
				defer func() {
					if err := h.Release(); err != nil {
						errsCh <- err
					}
				}()
				buf := make([]byte, 128)
				for r := 0; r < readsPerWorker; r++ {
					off := int64(((w*readsPerWorker + r) * 128) % (len(want) - len(buf)))
					n, err := h.ReadAt(buf, off)
					if err != nil {
						errsCh <- err
						return
					}
					if n != len(buf) || !bytes.Equal(buf, want[off:off+int64(len(buf))]) {
						errsCh <- io.ErrUnexpectedEOF
						return
					}
				}
			}(w)
		}
		close(start)
		wg.Wait()
		close(errsCh)
		for err := range errsCh {
			t.Fatalf("iter %d parallel read: %v", iter, err)
		}
		if err := base.Release(); err != nil {
			t.Fatalf("iter %d Release base: %v", iter, err)
		}
	}

	after := Stats()
	if after.OpenMappings != before.OpenMappings {
		t.Fatalf("open mappings berubah: before=%d after=%d", before.OpenMappings, after.OpenMappings)
	}
	if after.MappedBytes != before.MappedBytes {
		t.Fatalf("mapped bytes berubah: before=%d after=%d", before.MappedBytes, after.MappedBytes)
	}
	if after.OutstandingHandles != before.OutstandingHandles {
		t.Fatalf("outstanding handles berubah: before=%d after=%d", before.OutstandingHandles, after.OutstandingHandles)
	}
}
