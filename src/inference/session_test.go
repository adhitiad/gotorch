package inference

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// dummyInfer adalah fungsi inferensi sederhana untuk pengujian.
func dummyInfer(ctx context.Context, input any) (any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	switch v := input.(type) {
	case int:
		return v * 2, nil
	case string:
		return v + " processed", nil
	case error:
		return nil, v
	default:
		return nil, errs.ErrInvalidArgument
	}
}

// slowInfer adalah fungsi inferensi yang tertunda untuk menguji pembatalan.
func slowInfer(d time.Duration) InferFunc {
	return func(ctx context.Context, input any) (any, error) {
		select {
		case <-time.After(d):
			return input, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// TestSessionStatusString menguji representasi string status.
func TestSessionStatusString(t *testing.T) {
	tests := []struct {
		status SessionStatus
		want   string
	}{
		{SessionStatusNew, "new"},
		{SessionStatusRunning, "running"},
		{SessionStatusStopped, "stopped"},
		{SessionStatusClosed, "closed"},
	}
	for _, tt := range tests {
		if got := tt.status.String(); got != tt.want {
			t.Errorf("SessionStatus.String() = %q, want %q", got, tt.want)
		}
	}
}

// TestNewSessionValidation menguji validasi konstruktor.
func TestNewSessionValidation(t *testing.T) {
	if _, err := NewSession(0, 10, dummyInfer); err == nil {
		t.Fatal("maxWorkers 0 should be rejected")
	}
	if _, err := NewSession(-1, 10, dummyInfer); err == nil {
		t.Fatal("maxWorkers negative should be rejected")
	}
	if _, err := NewSession(1, -1, dummyInfer); err == nil {
		t.Fatal("maxQueue negative should be rejected")
	}
	if _, err := NewSession(1, 10, nil); err == nil {
		t.Fatal("nil infer should be rejected")
	}
}

// TestSessionStartStop menguji siklus hidup Start dan Stop.
func TestSessionStartStop(t *testing.T) {
	s, err := NewSession(2, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSessionStartInvalid menguji Start pada status yang tidak valid.
func TestSessionStartInvalid(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("first Start: %v", err)
	}
	if err := s.Start(ctx); err == nil {
		t.Fatal("second Start should be rejected")
	}

	s.Stop()

	if err := s.Start(ctx); err == nil {
		t.Fatal("Start after Stop should be rejected")
	}
}

// TestSessionClose menguji Close siklus hidup.
func TestSessionClose(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSessionCloseAfterStop menguji Close setelah Stop.
func TestSessionCloseAfterStop(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSessionSubmitBasic menguji Submit dasar.
func TestSessionSubmitBasic(t *testing.T) {
	s, err := NewSession(2, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSubmitNilContext menguji Submit dengan konteks nil.
func TestSubmitNilContext(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := s.Submit(nil, 1); err == nil {
		t.Fatal("Submit with nil context should be rejected")
	}
}

// TestSubmitNotRunning menguji Submit pada sesi yang tidak Running.
func TestSubmitNotRunning(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSubmitContextCanceled menguji Submit dengan konteks yang dibatalkan.
func TestSubmitContextCanceled(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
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

// TestSubmitErrorPropagates menguji bahwa kesalahan inferensi dipropagasi.
func TestSubmitErrorPropagates(t *testing.T) {
	s, err := NewSession(1, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	expectedErr := errors.New("infer error")
	resultCh, err := s.Submit(ctx, expectedErr)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	result := <-resultCh
	if result.Err != expectedErr {
		t.Fatalf("result.Err = %v, want %v", result.Err, expectedErr)
	}
}

// TestSessionContextCancellationDuringInfer menguji pembatalan selama inferensi.
func TestSessionContextCancellationDuringInfer(t *testing.T) {
	s, err := NewSession(1, 10, slowInfer(time.Second))
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	ctx := context.Background()
	if err := s.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	submitCtx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()

	ch, err := s.Submit(submitCtx, "test")
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	result := <-ch
	if result.Err != context.DeadlineExceeded {
		t.Fatalf("result.Err = %v, want context.DeadlineExceeded", result.Err)
	}
}

// TestSessionNilReceiver menguji metode dengan receiver nil.
func TestSessionNilReceiver(t *testing.T) {
	var s *Session
	if s.Status() != SessionStatusNew {
		t.Fatal("nil Status should return SessionStatusNew")
	}
	if s.IsRunning() {
		t.Fatal("nil IsRunning should return false")
	}
	stats := s.Stats()
	if stats.RequestsSubmitted != 0 {
		t.Fatal("nil Stats should return zero stats")
	}
}
