package generation

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

func tracingForward(t *testing.T, logitsToken int) func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
	t.Helper()
	return func(_ context.Context, _ []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		values := []float32{-1, -1, -1}
		values[logitsToken] = 1
		return mustTensor(t, values, 1, 1, 3), cache, nil
	}
}

func TestGeneratorTracedPrefillDecode(t *testing.T) {
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	g := NewGenerator(tracingForward(t, 1), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	g.Tracer = observability.NewTracer(recorder)
	res, err := g.Generate(context.Background(), []int64{9, 8}, StopOnMaxTokens(3))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(res) != 3 {
		t.Fatalf("res=%+v want 3 token", res)
	}
	records := recorder.Snapshot()
	if len(records) != 3 {
		t.Fatalf("records=%d want 3 (prefill + 2 decode): %+v", len(records), records)
	}
	wantStages := []observability.Stage{observability.StagePrefill, observability.StageDecode, observability.StageDecode}
	for i, want := range wantStages {
		if records[i].Stage != want || records[i].Phase != observability.PhaseFinish {
			t.Fatalf("record[%d]=stage %v phase %v want %v finish", i, records[i].Stage, records[i].Phase, want)
		}
		if i > 0 && (records[i].Trace.TraceID != records[0].Trace.TraceID || records[i].Trace.ParentSpanID != records[i-1].Trace.SpanID) {
			t.Fatalf("rantai span putus di %d: %+v", i, records[i].Trace)
		}
	}
}

func TestGeneratorTracedForwardErrorAndCancel(t *testing.T) {
	secret := errors.New("forward exploded with prompt secret")
	recorder, _ := observability.NewMemoryRecorder(4)
	failing := NewGenerator(func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error) {
		return nil, nil, secret
	}, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	failing.Tracer = observability.NewTracer(recorder)
	if _, err := failing.Generate(context.Background(), []int64{1}, StopOnMaxTokens(1)); err == nil {
		t.Fatal("forward gagal harus error")
	}
	records := recorder.Snapshot()
	if len(records) != 1 || records[0].Stage != observability.StagePrefill || records[0].Phase != observability.PhaseError {
		t.Fatalf("records=%+v", records)
	}
	data, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "secret") || strings.Contains(string(data), "exploded") {
		t.Fatalf("span record membocorkan teks error: %s", data)
	}

	recorder2, _ := observability.NewMemoryRecorder(4)
	ctx, cancel := context.WithCancel(context.Background())
	cancelling := NewGenerator(func(ctx context.Context, _ []int64, _ *KVCache) (*tensor.Tensor, *KVCache, error) {
		cancel()
		return nil, nil, ctx.Err()
	}, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	cancelling.Tracer = observability.NewTracer(recorder2)
	if _, err := cancelling.Generate(ctx, []int64{1}, StopOnMaxTokens(1)); err == nil {
		t.Fatal("cancel harus error")
	}
	records = recorder2.Snapshot()
	if len(records) != 1 || records[0].Phase != observability.PhaseCancelled || records[0].ErrorCategory != observability.ErrorCategoryCancelled {
		t.Fatalf("cancelled records=%+v", records)
	}
}
