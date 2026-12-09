package inference

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/observability"
)

// TestTextGeneratorTracedTokenizePrefillDecode membuktikan rantai span
// tokenize -> prefill -> decode dalam satu trace ketika tracer dipasang
// pada TextGenerator (prompt rahasia tidak masuk ke record span mana pun).
func TestTextGeneratorTracedTokenizePrefillDecode(t *testing.T) {
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	g := &TextGenerator{
		Tokenizer: makeTestTokenizer(t),
		ForwardFn: fakeForward,
		Sampling:  generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42},
		Limits:    TextLimits{MaxBatchSize: 1, MaxPromptTokens: 32, MaxNewTokens: 4, MaxTotalTokens: 40},
		Tracer:    observability.NewTracer(recorder),
	}
	res, err := g.Generate(context.Background(), TextRequest{Prompt: "SECRET PROMPT TEXT", MaxNewTokens: 2})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(res.GeneratedIDs) != 2 {
		t.Fatalf("generated=%v want 2", res.GeneratedIDs)
	}
	records := recorder.Snapshot()
	if len(records) != 3 {
		t.Fatalf("records=%d want tokenize+prefill+decode: %+v", len(records), records)
	}
	wantStages := []observability.Stage{observability.StageTokenize, observability.StagePrefill, observability.StageDecode}
	for i, want := range wantStages {
		if records[i].Stage != want {
			t.Fatalf("record[%d]=%v want %v", i, records[i].Stage, want)
		}
		if i > 0 && (records[i].Trace.TraceID != records[0].Trace.TraceID || records[i].Trace.ParentSpanID != records[i-1].Trace.SpanID) {
			t.Fatalf("rantai putus di %d: %+v", i, records[i].Trace)
		}
	}
	data, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "SECRET") {
		t.Fatalf("span record membocorkan prompt: %s", data)
	}
}
