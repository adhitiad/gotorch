package inference

import (
	"context"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/storage"
)

// TestSessionCloseConcurrentNoLeak adalah tes race deterministik R6 (T49.11):
// N sesi aktif bersamaan sementara Close dipanggil. Close wajib DITOLAK
// selama sesi aktif, sukses setelah nol sesi, dan seluruh handle storage
// kembali ke baseline (tidak ada kebocoran).
func TestSessionCloseConcurrentNoLeak(t *testing.T) {
	model := loadBenchGGUFModel(t)
	tracked, ok := model.(SessionTrackedModel)
	if !ok {
		t.Fatal("bench model does not implement SessionTrackedModel")
	}
	baseline := storage.Stats()

	const sessions = 4
	acquired := make(chan struct{}, sessions)
	release := make(chan struct{})
	errCh := make(chan error, sessions)
	var wg sync.WaitGroup
	for i := 0; i < sessions; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := tracked.AcquireSession(); err != nil {
				errCh <- err
				return
			}
			acquired <- struct{}{}
			<-release
			if err := tracked.ReleaseSession(); err != nil {
				errCh <- err
			}
		}()
	}
	for i := 0; i < sessions; i++ {
		<-acquired
	}
	// Close bersamaan harus ditolak selama sesi aktif.
	if err := model.Close(context.Background()); err == nil {
		t.Fatal("Close returned nil while sessions were active; it must be rejected")
	}
	close(release)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("session error: %v", err)
		}
	}
	// Setelah nol sesi, Close sukses.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close after sessions released: %v", err)
	}
	// Tidak ada handle/mapping yang tersisa di atas baseline.
	after := storage.Stats()
	if after != baseline {
		t.Fatalf("storage stats leak: baseline=%+v after=%+v", baseline, after)
	}
}
