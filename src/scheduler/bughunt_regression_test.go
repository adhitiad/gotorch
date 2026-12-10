package scheduler

import (
	"context"
	"sync"
	"testing"
	"time"
)

// ParallelFor bersifat sinkron: bila ctx dibatalkan di tengah jalan,
// ia tetap harus menunggu chunk yang sudah disubmit selesai sebelum
// kembali, agar pemanggil tidak menyentuh buffer hasil selagi chunk
// masih menulis.
func TestBughuntParallelForWaitsForRunningChunksOnCancel(t *testing.T) {
	s := mustNew(t, testConfig(1, 8))
	defer func() { _ = s.Close(context.Background()) }()

	started := make(chan struct{})
	releaseChunk := make(chan struct{})
	releaseAll := sync.OnceFunc(func() { close(releaseChunk) })
	// LIFO: releaseAll terdaftar sesudah defer Close, jadi berjalan
	// lebih dulu saat test gagal di tengah — Close tidak deadlock.
	defer releaseAll()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- s.ParallelFor(ctx, 4, 4, func(context.Context, int, int) error {
			close(started)
			<-releaseChunk // sengaja mengabaikan ctx seperti kerja berat
			return nil
		})
	}()

	<-started
	cancel()
	select {
	case err := <-done:
		t.Fatalf("ParallelFor kembali (%v) selagi chunk masih berjalan", err)
	case <-time.After(150 * time.Millisecond):
		// Masih menunggu dengan benar.
	}
	releaseAll()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("ParallelFor tidak kembali sesudah chunk selesai")
	}
}
