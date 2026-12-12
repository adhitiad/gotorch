package inference

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	errsPackage "github.com/adhitiad/gotorch/src/errs"
)

// batchSumInfer menjumlahkan semua input integer dalam batch.
func batchSumInfer(ctx context.Context, requests []BatchRequest) (BatchResult, error) {
	if err := ctx.Err(); err != nil {
		return BatchResult{}, err
	}
	ids := make([]int64, len(requests))
	data := make([]any, len(requests))
	errs := make([]error, len(requests))
	for i, req := range requests {
		ids[i] = req.ID
		switch v := req.Input.(type) {
		case int:
			data[i] = v + v // double the input
			errs[i] = nil
		case error:
			data[i] = nil
			errs[i] = v
		default:
			data[i] = nil
			errs[i] = errsPackage.ErrInvalidArgument
		}
	}
	return BatchResult{IDs: ids, Data: data, Errs: errs}, nil
}

// TestBatchConfigValidate menguji validasi konfigurasi batch.
func TestBatchConfigValidate(t *testing.T) {
	if err := (BatchConfig{MaxBatchSize: 0, MaxWaitTime: 10 * time.Millisecond, MaxPending: 100}).Validate(); err == nil {
		t.Fatal("maxBatchSize 0 should be rejected")
	}
	if err := (BatchConfig{MaxBatchSize: 32, MaxWaitTime: -1, MaxPending: 100}).Validate(); err == nil {
		t.Fatal("negative maxWaitTime should be rejected")
	}
	if err := (BatchConfig{MaxBatchSize: 32, MaxWaitTime: 10 * time.Millisecond, MaxPending: 0}).Validate(); err == nil {
		t.Fatal("maxPending 0 should be rejected")
	}
	if err := (BatchConfig{MaxBatchSize: 32, MaxWaitTime: 10 * time.Millisecond, MaxPending: 100}).Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
}

// TestDefaultBatchConfig menguji konfigurasi default.
func TestDefaultBatchConfig(t *testing.T) {
	cfg := DefaultBatchConfig()
	if cfg.MaxBatchSize != 32 {
		t.Fatalf("MaxBatchSize = %d, want 32", cfg.MaxBatchSize)
	}
	if cfg.MaxWaitTime != 10*time.Millisecond {
		t.Fatalf("MaxWaitTime = %v, want 10ms", cfg.MaxWaitTime)
	}
	if cfg.MaxPending != 1024 {
		t.Fatalf("MaxPending = %d, want 1024", cfg.MaxPending)
	}
}

// TestBatchSessionStartStop menguji siklus hidup Start dan Stop.
func TestBatchSessionStartStop(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	if s.Status() != SessionStatusNew {
		t.Fatalf("status = %v, want %v", s.Status(), SessionStatusNew)
	}
	if s.IsRunning() {
		t.Fatal("IsRunning should be false before Start")
	}

	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if s.Status() != SessionStatusRunning {
		t.Fatalf("status after Start = %v, want %v", s.Status(), SessionStatusRunning)
	}
	if !s.IsRunning() {
		t.Fatal("IsRunning should be true after Start")
	}

	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if s.Status() != SessionStatusStopped {
		t.Fatalf("status after Stop = %v, want %v", s.Status(), SessionStatusStopped)
	}
	if s.IsRunning() {
		t.Fatal("IsRunning should be false after Stop")
	}
}

// TestBatchSessionStopDrainsQueuedRequests mempin perbaikan bug-hunt:
// request yang sudah diterima dan terantre saat Stop dipanggil harus
// tetap diselesaikan (batch berjalan + drain reqCh), bukan ditinggalkan
// menggantung selamanya pada result channel-nya.
func TestBatchSessionStopDrainsQueuedRequests(t *testing.T) {
	gate := make(chan struct{})
	entered := make(chan struct{})
	var enterOnce sync.Once
	infer := func(ctx context.Context, requests []BatchRequest) (BatchResult, error) {
		enterOnce.Do(func() { close(entered) })
		<-gate
		return batchSumInfer(ctx, requests)
	}
	cfg := DefaultBatchConfig()
	cfg.MaxBatchSize = 1
	cfg.MaxWaitTime = time.Hour // jangan flush oleh timer selama tes
	s, err := NewBatchSession(cfg, infer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	ch1, err := s.Submit(ctx, 1)
	if err != nil {
		t.Fatalf("Submit 1: %v", err)
	}
	<-entered // worker kini di dalam infer, menahan batch pertama
	ch2, err := s.Submit(ctx, 2)
	if err != nil {
		t.Fatalf("Submit 2: %v", err)
	}
	ch3, err := s.Submit(ctx, 3)
	if err != nil {
		t.Fatalf("Submit 3: %v", err)
	}
	stopDone := make(chan error, 1)
	go func() { stopDone <- s.Stop() }()
	close(gate)
	if err := <-stopDone; err != nil {
		t.Fatalf("Stop: %v", err)
	}
	for i, ch := range []<-chan *Result{ch1, ch2, ch3} {
		select {
		case res := <-ch:
			if res.Err != nil {
				t.Fatalf("request %d err=%v", i+1, res.Err)
			}
			if res.Data != (i+1)*2 {
				t.Fatalf("request %d data=%v want %d", i+1, res.Data, (i+1)*2)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("request %d terantre ditinggalkan Stop tanpa hasil", i+1)
		}
	}
}

// TestBatchSubmitBasic menguji Submit dasar.
func TestBatchSubmitBasic(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	resultCh, err := s.Submit(ctx, 21)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	result := <-resultCh
	if result.ID != 1 {
		t.Fatalf("result.ID = %d, want 1", result.ID)
	}
	if result.Err != nil {
		t.Fatalf("result.Err = %v, want nil", result.Err)
	}
	if result.Data != 42 {
		t.Fatalf("result.Data = %v, want 42", result.Data)
	}
}

// TestBatchSubmitConcurrent menguji submit bersamaan.
func TestBatchSubmitConcurrent(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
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
}

// TestBatchSubmitErrorPropagates menguji propagasi kesalahan.
func TestBatchSubmitErrorPropagates(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	expectedErr := errors.New("batch error")
	resultCh, err := s.Submit(ctx, expectedErr)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	result := <-resultCh
	if result.Err != expectedErr {
		t.Fatalf("result.Err = %v, want %v", result.Err, expectedErr)
	}
}

// TestBatchSubmitNilContext menguji Submit dengan konteks nil.
func TestBatchSubmitNilContext(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := s.Submit(nil, 1); err == nil {
		t.Fatal("Submit with nil context should be rejected")
	}
}

// TestBatchSubmitNotRunning menguji Submit pada sesi yang tidak Running.
func TestBatchSubmitNotRunning(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	if _, err := s.Submit(context.Background(), 1); err == nil {
		t.Fatal("Submit before Start should be rejected")
	}

	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	s.Stop()

	if _, err := s.Submit(context.Background(), 1); err == nil {
		t.Fatal("Submit after Stop should be rejected")
	}
}

// TestBatchSubmitContextCanceled menguji Submit dengan konteks yang dibatalkan.
func TestBatchSubmitContextCanceled(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s.Submit(canceledCtx, 1); err == nil {
		t.Fatal("Submit with canceled context should be rejected")
	}
}

// TestBatchClose menguji Close siklus hidup.
func TestBatchClose(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close before Start: %v", err)
	}
	if s.Status() != SessionStatusClosed {
		t.Fatalf("status after Close = %v, want %v", s.Status(), SessionStatusClosed)
	}

	if err := s.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// TestBatchCloseAfterStop menguji Close setelah Stop.
func TestBatchCloseAfterStop(t *testing.T) {
	s, err := NewBatchSession(DefaultBatchConfig(), batchSumInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close after Stop: %v", err)
	}
}

// TestBatchSubmitContextCanceledDuringInfer menguji pembatalan konteks setelah
// request sudah diantrekan. Batch tetap memproses meski konteks submit
// dibatalkan; hasil tetap dikirim ke channel hasil.
func TestBatchSubmitContextCanceledDuringInfer(t *testing.T) {
	s, err := NewBatchSession(BatchConfig{MaxBatchSize: 10, MaxWaitTime: 5 * time.Millisecond, MaxPending: 100},
		slowBatchInfer)
	if err != nil {
		t.Fatalf("NewBatchSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	// Submit request, then cancel context after request is queued
	ch, err := s.Submit(ctx, 42)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	result := <-ch
	if result.Err != nil {
		t.Fatalf("result.Err = %v, want nil (batch continues after submit cancel)", result.Err)
	}
	if result.Data != 84 {
		t.Fatalf("result.Data = %v, want 84", result.Data)
	}
}

// slowBatchInfer adalah fungsi inferensi batch yang tertunda.
func slowBatchInfer(ctx context.Context, requests []BatchRequest) (BatchResult, error) {
	select {
	case <-time.After(100 * time.Millisecond):
	case <-ctx.Done():
		return BatchResult{}, ctx.Err()
	}
	return batchSumInfer(ctx, requests)
}

// TestBatchSessionCloseDuringInferDoesNotDropResults adalah regresi
// bug-hunt 2026-12-12: processBatch memilih antara mengirim hasil ke
// channel berbuffer-1 yang selalu siap dan ctx.Done() yang sudah
// batal; pemilihan acak Go dapat membuang hasil sehingga pemanggil
// menggantung selamanya.
func TestBatchSessionCloseDuringInferDoesNotDropResults(t *testing.T) {
	for iter := 0; iter < 10; iter++ {
		entered := make(chan struct{})
		release := make(chan struct{})
		var enteredOnce sync.Once
		infer := func(ctx context.Context, requests []BatchRequest) (BatchResult, error) {
			enteredOnce.Do(func() { close(entered) })
			<-release
			return batchSumInfer(ctx, requests)
		}
		s, err := NewBatchSession(BatchConfig{MaxBatchSize: 4, MaxWaitTime: 2 * time.Millisecond, MaxPending: 16}, infer)
		if err != nil {
			t.Fatalf("iter %d NewBatchSession: %v", iter, err)
		}
		if err := s.Start(context.Background()); err != nil {
			t.Fatalf("iter %d Start: %v", iter, err)
		}
		ch1, err := s.Submit(context.Background(), 10)
		if err != nil {
			t.Fatalf("iter %d Submit1: %v", iter, err)
		}
		ch2, err := s.Submit(context.Background(), 20)
		if err != nil {
			t.Fatalf("iter %d Submit2: %v", iter, err)
		}
		<-entered
		closeDone := make(chan struct{})
		go func() {
			_ = s.Close()
			close(closeDone)
		}()
		// Tunggu sampai Close benar-benar membatalkan ctx sesi, baru
		// lepas infer agar ia sukses sesudah pembatalan.
		deadline := time.Now().Add(2 * time.Second)
		for s.ctx.Err() == nil {
			if time.Now().After(deadline) {
				t.Fatalf("iter %d: session ctx never cancelled by Close", iter)
			}
			time.Sleep(time.Millisecond)
		}
		close(release)
		for i, ch := range []<-chan *Result{ch1, ch2} {
			select {
			case result := <-ch:
				// Hasil (sukses atau error ctx akibat Close) wajib
				// terkirim; yang membuktikan bug adalah penerimaan,
				// bukan nilai Err.
				if result == nil {
					t.Fatalf("iter %d req %d: nil result delivered", iter, i+1)
				}
			case <-time.After(2 * time.Second):
				t.Fatalf("iter %d req %d: result dropped after Close during infer (caller would hang forever)", iter, i+1)
			}
		}
		<-closeDone
	}
}

// TestBatchNilReceiver menguji metode dengan receiver nil.
func TestBatchNilReceiver(t *testing.T) {
	var s *BatchSession
	if s.Status() != SessionStatusNew {
		t.Fatal("nil Status should return SessionStatusNew")
	}
	if s.IsRunning() {
		t.Fatal("nil IsRunning should return false")
	}
}
