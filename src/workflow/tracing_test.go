package workflow

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

func TestToolInvokeTracedSuccessAndDenied(t *testing.T) {
	recorder, err := observability.NewMemoryRecorder(8)
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	registry := NewToolRegistry()
	registry.Tracer = observability.NewTracer(recorder)
	if err := registry.Register(validTool(echoHandler(&calls))); err != nil {
		t.Fatal(err)
	}
	ctx, err := observability.WithCorrelation(context.Background(), observability.Correlation{RequestID: "req-tool-1", TenantID: "tenant-a"})
	if err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"echo"}}
	out, err := registry.Invoke(ctx, policy, ToolCall{Name: "echo", Input: "secret-input-value"})
	if err != nil || out != "secret-input-value" {
		t.Fatalf("Invoke out=%v err=%v", out, err)
	}
	denied := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"other"}}
	if _, err := registry.Invoke(ctx, denied, ToolCall{Name: "echo", Input: "x"}); err == nil {
		t.Fatal("invoke di luar allowlist harus ditolak")
	}
	if calls != 1 {
		t.Fatalf("handler calls=%d want 1 (denied tidak menjalankan handler)", calls)
	}
	records := recorder.Snapshot()
	if len(records) != 2 {
		t.Fatalf("records=%d want 2: %+v", len(records), records)
	}
	if records[0].Stage != observability.StageToolExecution || records[0].Phase != observability.PhaseFinish {
		t.Fatalf("record[0]=%+v want tool.execute finish", records[0])
	}
	if records[0].Correlation.RequestID != "req-tool-1" {
		t.Fatalf("korelasi hilang: %+v", records[0].Correlation)
	}
	if records[1].Phase != observability.PhaseError || records[1].ErrorCategory != observability.ErrorCategoryUnauthorized {
		t.Fatalf("record denied=%+v want error/unauthorized", records[1])
	}
}
