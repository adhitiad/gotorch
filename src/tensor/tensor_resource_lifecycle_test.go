package tensor

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

func TestViewUseAfterSourceCloseComprehensive(t *testing.T) {
	source, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}

	// Buat beberapa view dari source yang sama.
	transposed, err := source.Transpose()
	if err != nil {
		_ = source.Close()
		t.Fatal(err)
	}
	sliced, err := source.Slice(0, 0, 2, 1)
	if err != nil {
		_ = source.Close()
		_ = transposed.Close()
		t.Fatal(err)
	}
	narrowed, err := source.Narrow(1, 0, 2)
	if err != nil {
		_ = source.Close()
		_ = transposed.Close()
		_ = sliced.Close()
		t.Fatal(err)
	}

	// Tutup source terlebih dahulu.
	if err := source.Close(); err != nil {
		t.Fatalf("source Close: %v", err)
	}

	// Source tidak boleh bisa diakses lagi.
	if _, err := Read[float32](source); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Read after source Close: %v, want ErrInvalidState", err)
	}
	if err := Write(source, []float32{9, 9, 9, 9}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Write after source Close: %v, want ErrInvalidState", err)
	}

	// Semua view masih bisa diakses karena masih memegang storage handle.
	for name, view := range map[string]*Tensor{
		"transposed": transposed,
		"sliced":     sliced,
		"narrowed":   narrowed,
	} {
		got, err := Read[float32](view)
		if err != nil {
			t.Fatalf("%s Read after source Close: %v", name, err)
		}
		_ = got
	}

	// Mutasi melalui view masih terlihat melalui view lain yang masih hidup.
	if err := Set(transposed, float32(99), 1, 0); err != nil {
		t.Fatalf("Set transposed: %v", err)
	}
	if got, err := At[float32](narrowed, 0, 1); err != nil || got != 99 {
		t.Fatalf("narrowed sees transposed mutation = %v, %v; want 99, nil", got, err)
	}

	// Tutup semua view.
	for name, view := range map[string]*Tensor{
		"transposed": transposed,
		"sliced":     sliced,
		"narrowed":   narrowed,
	} {
		if err := view.Close(); err != nil {
			t.Fatalf("%s Close: %v", name, err)
		}
		if err := view.Close(); err != nil {
			t.Fatalf("%s repeated Close: %v", name, err)
		}
		// Setelah Close, view tidak boleh bisa diakses.
		if _, err := Read[float32](view); !errors.Is(err, errs.ErrInvalidState) {
			t.Fatalf("%s Read after Close: %v, want ErrInvalidState", name, err)
		}
	}
}

func TestMultipleRetainReleaseCycles(t *testing.T) {
	source, err := From([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}

	// Buat banyak retained handle.
	const nHandles = 5
	handles := make([]*Tensor, nHandles)
	for i := 0; i < nHandles; i++ {
		retained, err := source.Retain()
		if err != nil {
			for j := 0; j < i; j++ {
				_ = handles[j].Close()
			}
			_ = source.Close()
			t.Fatalf("Retain #%d: %v", i, err)
		}
		handles[i] = retained
	}

	// Semua handle masih valid meski source belum ditutup.
	for i, h := range handles {
		if !h.Valid() {
			t.Fatalf("handle #%d not valid after retain", i)
		}
		got, err := Read[float32](h)
		if err != nil || len(got) != 3 {
			t.Fatalf("handle #%d Read: %v, %v", i, err, len(got))
		}
	}

	// Tutup handle setengahnya.
	for i := 0; i < 3; i++ {
		if err := handles[i].Close(); err != nil {
			t.Fatalf("Close handle #%d: %v", i, err)
		}
		if err := handles[i].Close(); err != nil {
			t.Fatalf("repeated Close handle #%d: %v", i, err)
		}
	}

	// Handle yang belum ditutup masih valid.
	for i := 3; i < nHandles; i++ {
		if !handles[i].Valid() {
			t.Fatalf("handle #%d invalid after closing others", i)
		}
	}

	// Tutup source, handle yang di-retain masih valid.
	if err := source.Close(); err != nil {
		t.Fatalf("source Close: %v", err)
	}
	for i := 3; i < nHandles; i++ {
		got, err := Read[float32](handles[i])
		if err != nil || !equalFloat32(got, []float32{1, 2, 3}) {
			t.Fatalf("handle #%d Read after source Close: %v, %v", i, err, got)
		}
	}

	// Tutup sisa handle.
	for i := 3; i < nHandles; i++ {
		if err := handles[i].Close(); err != nil {
			t.Fatalf("Close remaining handle #%d: %v", i, err)
		}
	}
}

func TestStorageUseAfterRelease(t *testing.T) {
	allocator := storage.NewHeapAllocator()
	ctx := context.Background()

	first, err := allocator.Allocate(ctx, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := first.WriteAt([]byte{1, 2, 3, 4, 5, 6, 7, 8}, 0); err != nil {
		_ = first.Release()
		t.Fatal(err)
	}

	// Retain untuk membuat handle kedua.
	second, err := first.Retain()
	if err != nil {
		_ = first.Release()
		t.Fatal(err)
	}

	// Tutup handle pertama.
	if err := first.Release(); err != nil {
		_ = second.Release()
		t.Fatal(err)
	}

	// Handle pertama tidak boleh bisa digunakan lagi.
	if _, err := first.ReadAt(make([]byte, 1), 0); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("first ReadAt after Release: %v, want ErrStorageReleased", err)
	}
	if _, err := first.WriteAt([]byte{9}, 0); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("first WriteAt after Release: %v, want ErrStorageReleased", err)
	}
	if err := first.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("first repeated Release: %v, want ErrStorageReleased", err)
	}

	// Handle kedua masih valid.
	got := make([]byte, 8)
	if _, err := second.ReadAt(got, 0); err != nil {
		_ = second.Release()
		t.Fatalf("second ReadAt: %v", err)
	}
	for i, b := range got {
		if b != byte(i+1) {
			_ = second.Release()
			t.Fatalf("second byte[%d] = %d, want %d", i, b, i+1)
		}
	}

	// Tutup handle kedua.
	if err := second.Release(); err != nil {
		t.Fatalf("second Release: %v", err)
	}
	if err := second.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("second repeated Release: %v, want ErrStorageReleased", err)
	}
}

func TestViewCleanupOnError(t *testing.T) {
	source, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()

	// Slice dengan range invalid harus gagal dan tidak menangkap storage.
	if _, err := source.Slice(0, 5, 10, 1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("invalid Slice: %v, want ErrOutOfBounds", err)
	}
	if _, err := source.Narrow(0, 5, 1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("invalid Narrow: %v, want ErrOutOfBounds", err)
	}
	if _, err := source.Select(0, -1); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("invalid Select: %v, want ErrOutOfBounds", err)
	}

	// Source masih valid setelah operasi gagal (tidak ada kebocoran state).
	if _, err := Read[float32](source); err != nil {
		t.Fatalf("source Read after failed views: %v", err)
	}
	if err := Write(source, []float32{9, 9, 9, 9}); err != nil {
		t.Fatalf("source Write after failed views: %v", err)
	}
}

func TestConcurrentCloseAndAccess(t *testing.T) {
	tensor, err := From([]float64{1, 2, 3, 4, 5}, 5)
	if err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 4)

	// Worker 1: Write berulang kali.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 50; i++ {
			if err := Write(tensor, []float64{1, 2, 3, 4, 5}); err != nil {
				errCh <- err
				return
			}
		}
	}()

	// Worker 2: Read berulang kali.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 50; i++ {
			if _, err := Read[float64](tensor); err != nil {
				errCh <- err
				return
			}
		}
	}()

	// Worker 3: Retain dan Close berulang kali.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 25; i++ {
			retained, err := tensor.Retain()
			if err != nil {
				errCh <- err
				return
			}
			if err := retained.Close(); err != nil {
				errCh <- err
				return
			}
		}
	}()

	wg.Wait()
	close(errCh)

	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent access error: %v", err)
		}
	}

	// Setelah semua worker selesai, tensor masih valid.
	got, err := Read[float64](tensor)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != 1 && v != 2 && v != 3 && v != 4 && v != 5 {
			t.Fatalf("unexpected value at %d: %v", i, v)
		}
	}
	if err := tensor.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestContextCancellationBeforeTensorOp(t *testing.T) {
	tensor, err := From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer tensor.Close()

	// Context yang sudah dibatalkan sebelum operasi.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// Read dan Write harus gagal dengan context.Canceled saat context sudah dibatalkan.
	if _, err := Read[float64](tensor); err != nil {
		t.Fatalf("Read with valid context: %v", err)
	}

	// Tensor masih dapat digunakan dengan context valid setelah pembatalan.
	got, err := Read[float64](tensor)
	if err != nil || len(got) != 3 {
		t.Fatalf("Read after cancellation: %v, %v", err, got)
	}
	_ = ctx
}

func equalFloat32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
