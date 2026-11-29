package inference

import (
	"context"
	"sync"
	"testing"
	"time"
)

// TestSessionConcurrentSubmit menguji submit bersamaan.
func TestSessionConcurrentSubmit(t *testing.T) {
	s, err := NewSession(4, 100, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	var wg sync.WaitGroup
	numRequests := 50
	for i := 0; i < numRequests; i++ {
		wg.Add(1)
		go func(val int) {
			defer wg.Done()
			resultCh, err := s.Submit(ctx, val)
			if err != nil {
				t.Errorf("Submit(%d): %v", val, err)
				return
			}
			result := <-resultCh
			if result.Err != nil {
				t.Errorf("result.Err for %d: %v", val, result.Err)
			}
			if result.Data != val*2 {
				t.Errorf("result.Data for %d = %v, want %d", val, result.Data, val*2)
			}
		}(i)
	}
	wg.Wait()

	// Tunggu hingga ActiveRequests kembali ke 0 (maksimal 5 detik)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		stats := s.Stats()
		if stats.ActiveRequests == 0 {
			break
		}
		time.Sleep(time.Millisecond)
	}

	stats := s.Stats()
	if stats.RequestsCompleted != int64(numRequests) {
		t.Errorf("RequestsCompleted = %d, want %d", stats.RequestsCompleted, numRequests)
	}
	if stats.ActiveRequests != 0 {
		t.Errorf("ActiveRequests = %d, want 0", stats.ActiveRequests)
	}
}

// TestSessionQueueFull menguji penolakan saat antrean penuh.
func TestSessionQueueFull(t *testing.T) {
	s, err := NewSession(1, 5, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	slow := slowInfer(100 * time.Millisecond)
	s.mu.Lock()
	s.infer = slow
	s.mu.Unlock()

	var rejected bool
	for i := 0; i < 20; i++ {
		_, err := s.Submit(ctx, i)
		if err != nil {
			rejected = true
			break
		}
	}
	if !rejected {
		t.Fatal("expected queue full rejection")
	}
}

// TestSessionStats menguji statistik sesi.
func TestSessionStats(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	for i := 0; i < 3; i++ {
		ch, err := s.Submit(ctx, i)
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		<-ch
	}

	stats := s.Stats()
	if stats.RequestsSubmitted != 3 {
		t.Errorf("RequestsSubmitted = %d, want 3", stats.RequestsSubmitted)
	}
	if stats.RequestsCompleted != 3 {
		t.Errorf("RequestsCompleted = %d, want 3", stats.RequestsCompleted)
	}
	if stats.RequestsFailed != 0 {
		t.Errorf("RequestsFailed = %d, want 0", stats.RequestsFailed)
	}
	if stats.ActiveRequests != 0 {
		t.Errorf("ActiveRequests = %d, want 0", stats.ActiveRequests)
	}
}

// TestSessionMultipleSessions menguji beberapa sesi independen.
func TestSessionMultipleSessions(t *testing.T) {
	s1, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession s1: %v", err)
	}
	s2, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession s2: %v", err)
	}
	ctx := context.Background()
	if err := s1.Start(ctx); err != nil {
		t.Fatalf("Start s1: %v", err)
	}
	if err := s2.Start(ctx); err != nil {
		t.Fatalf("Start s2: %v", err)
	}
	defer s1.Close()
	defer s2.Close()

	ch1, _ := s1.Submit(ctx, 10)
	ch2, _ := s2.Submit(ctx, 20)

	r1 := <-ch1
	r2 := <-ch2
	if r1.Data != 20 {
		t.Fatalf("r1.Data = %v, want 20", r1.Data)
	}
	if r2.Data != 40 {
		t.Fatalf("r2.Data = %v, want 40", r2.Data)
	}
}
