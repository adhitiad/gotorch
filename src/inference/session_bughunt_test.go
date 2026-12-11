package inference

import (
	"context"
	"sync"
	"testing"
	"time"
)

// TestSessionSubmitVsStopNoStrandedWork mempin bug-hunt D1:
// Submit yang lolos pemeriksaan status tidak boleh terdampar di
// antrean setelah worker terakhir keluar saat Stop berjalan.
// Setiap Submit yang diterima harus menghasilkan Result; yang
// ditolak harus error.
func TestSessionSubmitVsStopNoStrandedWork(t *testing.T) {
	for iteration := 0; iteration < 60; iteration++ {
		sess, err := NewSession(1, 4, func(ctx context.Context, input any) (any, error) {
			return input, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := sess.Start(context.Background()); err != nil {
			t.Fatal(err)
		}

		const submitters = 8
		release := make(chan struct{})
		results := make(chan *Result, submitters)
		var wg sync.WaitGroup
		for i := 0; i < submitters; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-release
				ch, err := sess.Submit(context.Background(), "x")
				if err != nil {
					return
				}
				select {
				case r := <-ch:
					results <- r
				case <-time.After(3 * time.Second):
					t.Errorf("iterasi %d: result menggantung (pekerjaan terdampar)", iteration)
				}
			}()
		}
		go func() {
			<-release
			_ = sess.Stop()
		}()
		close(release)
		wg.Wait()
		if err := sess.Close(); err != nil {
			t.Fatalf("iterasi %d Close: %v", iteration, err)
		}
		if stats := sess.Stats(); stats.ActiveRequests != 0 {
			t.Fatalf("iterasi %d: ActiveRequests=%d setelah Close, want 0", iteration, stats.ActiveRequests)
		}
	}
}
