package observability

import (
	"testing"
	"time"
)

func spanAt(stage Stage, startMs, durMs int) SpanRecord {
	start := waktuLog.Add(time.Duration(startMs) * time.Millisecond)
	dur := time.Duration(durMs) * time.Millisecond
	return SpanRecord{
		Stage: stage, Phase: PhaseFinish, ErrorCategory: ErrorCategoryNone,
		StartedAt: start, EndedAt: start.Add(dur), Duration: dur,
	}
}

func TestSummarizeSpansLoadTTFTInterToken(t *testing.T) {
	records := []SpanRecord{
		spanAt(StageDecode, 40, 5),
		spanAt(StageModelLoad, -100, 180),
		spanAt(StageTokenize, 0, 5),
		spanAt(StageDecode, 25, 5),
		spanAt(StagePrefill, 5, 20),
		spanAt(Stage("asing"), 0, 999), // dilewati
	}
	summary := SummarizeSpans(records)
	if summary.SpanCount != 5 {
		t.Fatalf("spanCount=%d want 5 (asing dilewati)", summary.SpanCount)
	}
	if summary.Basis != TimingBasisSpans {
		t.Fatalf("basis=%q", summary.Basis)
	}
	if summary.Load == nil || summary.Load.Count != 1 || summary.Load.Avg != 180*time.Millisecond {
		t.Fatalf("load=%+v want count1 avg180ms", summary.Load)
	}
	if summary.TTFT == nil || *summary.TTFT != 30*time.Millisecond {
		t.Fatalf("ttft=%v want 30ms (mulai tokenize t0 sampai decode pertama selesai t30)", summary.TTFT)
	}
	if summary.InterTokenCount != 1 || summary.InterTokenAvg == nil || *summary.InterTokenAvg != 15*time.Millisecond || *summary.InterTokenMax != 15*time.Millisecond {
		t.Fatalf("inter-token count=%d avg=%v max=%v want 1/15ms/15ms", summary.InterTokenCount, summary.InterTokenAvg, summary.InterTokenMax)
	}
	// Stages terurut nama: decode, model.load, prefill, tokenize.
	wantOrder := []Stage{StageDecode, StageModelLoad, StagePrefill, StageTokenize}
	if len(summary.Stages) != len(wantOrder) {
		t.Fatalf("stages=%v", summary.Stages)
	}
	for i, want := range wantOrder {
		if summary.Stages[i].Stage != want {
			t.Fatalf("stages[%d]=%v want %v", i, summary.Stages[i].Stage, want)
		}
	}
	decode := summary.Stages[0]
	if decode.Count != 2 || decode.Total != 10*time.Millisecond || decode.Avg != 5*time.Millisecond {
		t.Fatalf("decode timing=%+v", decode)
	}
}

func TestSummarizeSpansEmptyAndPrefillOnly(t *testing.T) {
	empty := SummarizeSpans(nil)
	if empty.SpanCount != 0 || empty.Load != nil || empty.TTFT != nil || empty.InterTokenAvg != nil {
		t.Fatalf("empty=%+v", empty)
	}
	prefillOnly := SummarizeSpans([]SpanRecord{spanAt(StagePrefill, 0, 10)})
	if prefillOnly.TTFT != nil {
		t.Fatalf("ttft tanpa decode harus nil: %v", *prefillOnly.TTFT)
	}
	singleDecode := SummarizeSpans([]SpanRecord{spanAt(StageDecode, 3, 7)})
	if singleDecode.TTFT == nil || *singleDecode.TTFT != 7*time.Millisecond {
		t.Fatalf("ttft decode tunggal=%v want 7ms", singleDecode.TTFT)
	}
	if singleDecode.InterTokenAvg != nil {
		t.Fatal("inter-token tanpa pasangan harus nil")
	}
}
