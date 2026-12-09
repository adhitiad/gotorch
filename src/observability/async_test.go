package observability

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"
)

// blockingSink menahan setiap Emit sampai release ditutup; entered
// menerima sinyal masuk setiap panggilan.
type blockingSink struct {
	entered chan struct{}
	release chan struct{}

	mu      sync.Mutex
	records []LogRecord
}

func newBlockingSink() *blockingSink {
	return &blockingSink{entered: make(chan struct{}, 8), release: make(chan struct{})}
}

func (s *blockingSink) Emit(record LogRecord) error {
	select {
	case s.entered <- struct{}{}:
	default:
	}
	<-s.release
	s.mu.Lock()
	s.records = append(s.records, record)
	s.mu.Unlock()
	return nil
}

func (s *blockingSink) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.records)
}

func logRecordPesan(msg string) LogRecord {
	return LogRecord{Time: waktuLog, Level: LevelInfo, Message: msg}
}

func TestAsyncSinkBoundedDropAndFlushOnClose(t *testing.T) {
	next := newBlockingSink()
	sink, err := NewAsyncSink(next, AsyncSinkConfig{Capacity: 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := sink.Emit(logRecordPesan("model.load")); err != nil {
		t.Fatal(err)
	}
	<-next.entered // worker sibuk memegang record pertama
	if err := sink.Emit(logRecordPesan("decode")); err != nil {
		t.Fatal(err)
	}
	// Antrean penuh (1 slot) dan worker sibuk: Emit ketiga tidak boleh
	// memblokir dan harus terhitung dropped.
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = sink.Emit(logRecordPesan("tokenize"))
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Emit memblokir saat antrean penuh")
	}
	if got := sink.Stats().Dropped; got != 1 {
		t.Fatalf("dropped=%d want 1", got)
	}
	close(next.release)
	if err := sink.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if next.count() != 2 {
		t.Fatalf("delivered records=%d want 2", next.count())
	}
	stats := sink.Stats()
	if stats.Delivered != 2 || stats.Enqueued != 2 {
		t.Fatalf("stats=%+v want delivered=enqueued=2", stats)
	}
	// Emit setelah Close: dropped, tidak panic, tidak terkirim.
	_ = sink.Emit(logRecordPesan("prefill"))
	if got := sink.Stats().Dropped; got != 2 {
		t.Fatalf("dropped setelah close=%d want 2", got)
	}
	if err := sink.Close(context.Background()); err != nil {
		t.Fatalf("Close kedua harus idempoten: %v", err)
	}
}

func TestAsyncSinkDeliverSyncFallback(t *testing.T) {
	next := newBlockingSink()
	sink, err := NewAsyncSink(next, AsyncSinkConfig{Capacity: 1, OnFull: OverflowDeliverSync})
	if err != nil {
		t.Fatal(err)
	}
	_ = sink.Emit(logRecordPesan("model.load"))
	<-next.entered
	_ = sink.Emit(logRecordPesan("decode")) // masuk antrean
	// Antrean penuh: record ketiga dikirim sinkron pada goroutine ini.
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = sink.Emit(logRecordPesan("tokenize"))
	}()
	<-next.entered // panggilan sinkron masuk ke Emit sink
	close(next.release)
	<-done
	if err := sink.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if next.count() != 3 {
		t.Fatalf("records=%d want 3 (termasuk fallback sinkron)", next.count())
	}
	if got := sink.Stats().Dropped; got != 0 {
		t.Fatalf("dropped=%d want 0 pada fallback sinkron", got)
	}
}

func TestAsyncSinkFailuresAndPanicsCountedNotThrown(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	next := LogSinkFunc(func(LogRecord) error {
		mu.Lock()
		calls++
		n := calls
		mu.Unlock()
		switch n {
		case 1:
			return errors.New("disk exploded")
		case 2:
			panic("sink bug dengan SECRET di panic")
		default:
			return nil
		}
	})
	// Capacity 0: mode sinkron deterministik.
	sink, err := NewAsyncSink(next, AsyncSinkConfig{Capacity: 0})
	if err != nil {
		t.Fatal(err)
	}
	for _, msg := range []string{"model.load", "decode", "tokenize"} {
		if err := sink.Emit(logRecordPesan(msg)); err != nil {
			t.Fatalf("Emit tidak boleh mengembalikan error pengiriman: %v", err)
		}
	}
	stats := sink.Stats()
	if stats.Failed != 2 || stats.Panics != 1 || stats.Delivered != 1 {
		t.Fatalf("stats=%+v want failed=2 panics=1 delivered=1", stats)
	}
	if err := sink.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestAsyncSinkExpiry(t *testing.T) {
	next := newBlockingSink()
	var clockMu sync.Mutex
	nowVal := waktuLog
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return nowVal
	}
	sink, err := NewAsyncSink(next, AsyncSinkConfig{Capacity: 4, MaxAge: time.Minute, Now: nowFn})
	if err != nil {
		t.Fatal(err)
	}
	_ = sink.Emit(logRecordPesan("model.load"))
	<-next.entered
	_ = sink.Emit(logRecordPesan("decode")) // antre pada waktuLog
	clockMu.Lock()
	nowVal = waktuLog.Add(2 * time.Hour)
	clockMu.Unlock()
	close(next.release)
	if err := sink.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	stats := sink.Stats()
	if stats.Expired != 1 || stats.Delivered != 1 {
		t.Fatalf("stats=%+v want expired=1 delivered=1", stats)
	}
}

func TestAsyncSinkCloseTimeoutReturnsContextError(t *testing.T) {
	next := newBlockingSink()
	sink, err := NewAsyncSink(next, AsyncSinkConfig{Capacity: 2})
	if err != nil {
		t.Fatal(err)
	}
	_ = sink.Emit(logRecordPesan("model.load"))
	<-next.entered
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if err := sink.Close(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Close err=%v want DeadlineExceeded", err)
	}
	close(next.release)
	if err := sink.Close(context.Background()); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Close kedua harus mengembalikan error tersimpan yang sama: %v", err)
	}
}

func TestAsyncSinkValidation(t *testing.T) {
	if _, err := NewAsyncSink(nil, AsyncSinkConfig{Capacity: 1}); err == nil {
		t.Fatal("next nil harus ditolak")
	}
	if _, err := NewAsyncSink(NopLogSink{}, AsyncSinkConfig{Capacity: -1}); err == nil {
		t.Fatal("capacity negatif harus ditolak")
	}
	if _, err := NewAsyncSink(NopLogSink{}, AsyncSinkConfig{MaxAge: -time.Second}); err == nil {
		t.Fatal("MaxAge negatif harus ditolak")
	}
	if _, err := NewAsyncSink(NopLogSink{}, AsyncSinkConfig{OnFull: OverflowPolicy(99)}); err == nil {
		t.Fatal("kebijakan overflow asing harus ditolak")
	}
	// Record tidak valid terhitung Rejected, tidak mencapai sink.
	sink, err := NewAsyncSink(NopLogSink{}, AsyncSinkConfig{Capacity: 0})
	if err != nil {
		t.Fatal(err)
	}
	_ = sink.Emit(LogRecord{Level: LevelInfo, Message: "kalimat bebas SECRET"})
	if got := sink.Stats().Rejected; got != 1 {
		t.Fatalf("rejected=%d want 1", got)
	}
	if !strings.Contains(OverflowDeliverSync.String(), "deliver") {
		t.Fatal("String kebijakan tidak stabil")
	}
}
