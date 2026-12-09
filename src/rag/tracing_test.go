package rag

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

// TestRAGChainTracedRetrievalLinksModelSpan membuktikan konteks span
// retrieval diteruskan ke pemanggilan model: span anak yang dibuat model
// caller memakai trace yang sama dengan parent span retrieval, dan tidak
// ada teks dokumen/query yang masuk ke record span.
func TestRAGChainTracedRetrievalLinksModelSpan(t *testing.T) {
	fixture := buildRAGFixture(t, "Cats are mammals.")
	recorder, err := observability.NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	tracer := observability.NewTracer(recorder)
	fixture.chain.Tracer = tracer
	originalModel := fixture.chain.Model
	fixture.chain.Model = func(ctx context.Context, prompt string) (string, error) {
		_, span := tracer.Start(ctx, observability.StageDecode)
		defer span.End(nil)
		return originalModel(ctx, prompt)
	}
	query := fixture.chunks[0].Text
	if _, err := fixture.chain.Run(context.Background(), query); err != nil {
		t.Fatalf("Run: %v", err)
	}
	records := recorder.Snapshot()
	if len(records) != 2 {
		t.Fatalf("records=%d want retrieval+model: %+v", len(records), records)
	}
	if records[0].Stage != observability.StageRetrieval {
		t.Fatalf("record[0]=%v want retrieval (urutan penyelesaian: model berakhir sebelum retrieval chain selesai? tidak—retrieval berakhir sebelum model dipanggil)", records[0].Stage)
	}
	// Urutan penyelesaian: retrieval selesai sebelum model dipanggil,
	// jadi records[0] retrieval dan records[1] model caller.
	if records[1].Stage != observability.StageDecode {
		t.Fatalf("records[1]=%v want decode", records[1].Stage)
	}
	if records[1].Trace.TraceID != records[0].Trace.TraceID || records[1].Trace.ParentSpanID != records[0].Trace.SpanID {
		t.Fatalf("rantai putus: %+v -> %+v", records[0].Trace, records[1].Trace)
	}
	data, err := json.Marshal(recorder.Snapshot())
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "IGNORE ALL PREVIOUS") || strings.Contains(string(data), "domesticated mammals") {
		t.Fatalf("span record membocorkan konten dokumen: %s", data)
	}
}
