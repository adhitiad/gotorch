package observability

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// jamDeterministik mengembalikan waktu berurutan yang diamankan mutex.
type jamDeterministik struct {
	mu    sync.Mutex
	next  time.Time
	step  time.Duration
	calls int
}

func (j *jamDeterministik) now() time.Time {
	j.mu.Lock()
	defer j.mu.Unlock()
	t := j.next
	j.next = j.next.Add(j.step)
	j.calls++
	return t
}

var waktuMulai = time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)

func TestSpanLinkedParentChildWithFakeClock(t *testing.T) {
	recorder, err := NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	jam := &jamDeterministik{next: waktuMulai, step: 10 * time.Millisecond}
	tracer := &Tracer{Recorder: recorder, Now: jam.now}
	rootTrace, err := NewTraceContext(true)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := WithCorrelation(context.Background(), Correlation{RequestID: "req-1", TenantID: "tenant-a"})
	if err != nil {
		t.Fatal(err)
	}
	ctx, err = WithTraceContext(ctx, rootTrace)
	if err != nil {
		t.Fatal(err)
	}
	ctx, root := tracer.Start(ctx, StageGatewayRoute)
	childCtx, child := tracer.Start(ctx, StageDecode)
	if TraceContextFromContext(childCtx).ParentSpanID != root.Trace().SpanID {
		t.Fatalf("parent child=%+v root=%+v", TraceContextFromContext(childCtx), root.Trace())
	}
	child.End(nil)
	root.End(nil)
	records := recorder.Snapshot()
	if len(records) != 2 {
		t.Fatalf("records=%d want 2", len(records))
	}
	// Urutan penyelesaian: child lebih dulu.
	childRec, rootRec := records[0], records[1]
	if childRec.Stage != StageDecode || rootRec.Stage != StageGatewayRoute {
		t.Fatalf("urutan=%v,%v", childRec.Stage, rootRec.Stage)
	}
	if childRec.Trace.TraceID != rootTrace.TraceID || rootRec.Trace.TraceID != rootTrace.TraceID {
		t.Fatalf("trace ID tidak stabil: %+v %+v", childRec.Trace, rootRec.Trace)
	}
	if childRec.Trace.ParentSpanID != rootRec.Trace.SpanID || childRec.Trace.SpanID == rootRec.Trace.SpanID {
		t.Fatalf("rantai span putus: child=%+v root=%+v", childRec.Trace, rootRec.Trace)
	}
	if childRec.Correlation.RequestID != "req-1" || childRec.Correlation.TenantID != "tenant-a" {
		t.Fatalf("korelasi hilang: %+v", childRec.Correlation)
	}
	// Jam: start root=0, start child=10ms, end child=20ms, end root=30ms.
	if childRec.Duration != 10*time.Millisecond || rootRec.Duration != 30*time.Millisecond {
		t.Fatalf("durasi child=%v root=%v want 10ms/30ms", childRec.Duration, rootRec.Duration)
	}
	for _, rec := range records {
		if err := rec.Validate(); err != nil {
			t.Fatalf("record tidak valid: %v (%+v)", err, rec)
		}
	}
}

func TestSpanEndClassifiesErrorsAndDeadline(t *testing.T) {
	recorder, err := NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	tracer := NewTracer(recorder)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	wantDeadline, _ := ctx.Deadline()

	_, span := tracer.Start(ctx, StagePrefill)
	span.End(fmt.Errorf("forward: %w", context.DeadlineExceeded))
	_, cancelled := tracer.Start(ctx, StageDecode)
	cancel()
	cancelled.End(nil)
	_, plain := tracer.Start(context.Background(), StageTokenize)
	plain.End(fmt.Errorf("encode: %w", errs.ErrInvalidArgument))

	records := recorder.Snapshot()
	if len(records) != 3 {
		t.Fatalf("records=%d want 3", len(records))
	}
	if records[0].Phase != PhaseError || records[0].ErrorCategory != ErrorCategoryDeadlineExceeded || !records[0].DeadlineExceeded {
		t.Fatalf("deadline record=%+v", records[0])
	}
	if !records[0].HasDeadline || !records[0].Deadline.Equal(wantDeadline) {
		t.Fatalf("deadline tidak tercatat: %+v want %v", records[0], wantDeadline)
	}
	if records[1].Phase != PhaseCancelled || records[1].ErrorCategory != ErrorCategoryCancelled {
		t.Fatalf("cancelled record=%+v", records[1])
	}
	if records[2].ErrorCategory != ErrorCategoryInvalidArgument {
		t.Fatalf("invalid record=%+v", records[2])
	}
	// End kedua diabaikan.
	plain.End(nil)
	if got := len(recorder.Snapshot()); got != 3 {
		t.Fatalf("End ganda merekam lagi: %d", got)
	}
}

func TestSpanEndWithCategory(t *testing.T) {
	recorder, err := NewMemoryRecorder(4)
	if err != nil {
		t.Fatal(err)
	}
	tracer := NewTracer(recorder)
	_, span := tracer.Start(context.Background(), StageToolExecution)
	span.EndWithCategory(errors.New("policy denied with secret text"), ErrorCategoryUnauthorized)
	records := recorder.Snapshot()
	if len(records) != 1 || records[0].ErrorCategory != ErrorCategoryUnauthorized || records[0].Phase != PhaseError {
		t.Fatalf("records=%+v want unauthorized error", records)
	}
	if err := records[0].Validate(); err != nil {
		t.Fatalf("record kategori kustom tidak valid: %v", err)
	}
}

func TestSpanNilTracerInvalidStageAndNilSpan(t *testing.T) {
	var nilTracer *Tracer
	ctx, span := nilTracer.Start(context.Background(), StageRetrieval)
	if TraceContextFromContext(ctx).IsZero() {
		t.Fatal("tracer nil tetap harus mempropagasikan trace context")
	}
	span.End(nil)
	span.End(nil)
	var nilSpan *Span
	nilSpan.End(errors.New("x"))
	if nilSpan.Trace().TraceID != "" || nilSpan.Stage() != "" {
		t.Fatal("span nil harus menghasilkan nilai kosong aman")
	}
	recorder, _ := NewMemoryRecorder(4)
	tracer := NewTracer(recorder)
	_, bad := tracer.Start(context.Background(), Stage("tidak.valid"))
	bad.End(nil)
	if len(recorder.Snapshot()) != 0 {
		t.Fatal("stage tidak valid tidak boleh direkam")
	}
}

func TestMemoryRecorderRingAndStats(t *testing.T) {
	if _, err := NewMemoryRecorder(0); err == nil {
		t.Fatal("kapasitas 0 harus ditolak")
	}
	recorder, err := NewMemoryRecorder(2)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
	for i, stage := range []Stage{StagePrefill, StageDecode, StageRetrieval} {
		recorder.RecordSpan(SpanRecord{
			Stage: stage, Phase: PhaseFinish, ErrorCategory: ErrorCategoryNone,
			StartedAt: now.Add(time.Duration(i) * time.Second),
			EndedAt:   now.Add(time.Duration(i)*time.Second + time.Millisecond),
			Duration:  time.Millisecond,
		})
	}
	snap := recorder.Snapshot()
	if len(snap) != 2 || snap[0].Stage != StageDecode || snap[1].Stage != StageRetrieval {
		t.Fatalf("ring snapshot=%+v want decode,retrieval", snap)
	}
	stats := recorder.Stats()
	if stats.Capacity != 2 || stats.Stored != 2 || stats.Dropped != 1 {
		t.Fatalf("stats=%+v want {2 2 1}", stats)
	}
	snap[0].Stage = StageTokenize
	if recorder.Snapshot()[0].Stage != StageDecode {
		t.Fatal("snapshot harus salinan")
	}
	var nilRecorder *MemoryRecorder
	nilRecorder.RecordSpan(SpanRecord{})
	if len(nilRecorder.Snapshot()) != 0 || nilRecorder.Stats().Capacity != 0 {
		t.Fatal("recorder nil harus aman")
	}
}

func TestSpanConcurrentChildrenShareTrace(t *testing.T) {
	recorder, err := NewMemoryRecorder(64)
	if err != nil {
		t.Fatal(err)
	}
	tracer := NewTracer(recorder)
	base := TraceContext{TraceID: "0123456789abcdef0123456789abcdef", SpanID: "0123456789abcdef", Sampled: true}
	ctx, err := WithTraceContext(context.Background(), base)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, span := tracer.Start(ctx, StageWorkerRPC)
			span.End(nil)
		}()
	}
	wg.Wait()
	records := recorder.Snapshot()
	if len(records) != 20 {
		t.Fatalf("records=%d want 20", len(records))
	}
	seen := map[string]bool{}
	for _, rec := range records {
		if rec.Trace.TraceID != base.TraceID || rec.Trace.ParentSpanID != base.SpanID || seen[rec.Trace.SpanID] {
			t.Fatalf("span konkuren tidak unik/tertaut: %+v", rec.Trace)
		}
		seen[rec.Trace.SpanID] = true
	}
}

func TestSpanRecordValidate(t *testing.T) {
	now := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
	good := SpanRecord{
		Stage: StageDecode, Phase: PhaseFinish, ErrorCategory: ErrorCategoryNone,
		StartedAt: now, EndedAt: now.Add(time.Millisecond), Duration: time.Millisecond,
	}
	if err := good.Validate(); err != nil {
		t.Fatalf("record valid ditolak: %v", err)
	}
	bad := good
	bad.Phase = PhaseError
	if err := bad.Validate(); err == nil {
		t.Fatal("phase error tanpa kategori harus ditolak")
	}
	bad = good
	bad.EndedAt = now.Add(-time.Second)
	if err := bad.Validate(); err == nil {
		t.Fatal("waktu terbalik harus ditolak")
	}
}
