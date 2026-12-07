package inspect

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/scheduler"
)

func TestCollectDiagnosticsWithSources(t *testing.T) {
	sched, err := scheduler.New(scheduler.DefaultConfig())
	if err != nil {
		t.Fatalf("scheduler: %v", err)
	}
	defer func() { _ = sched.Close(context.Background()) }()
	if err := sched.SubmitWait(context.Background(), func(context.Context) error { return nil }); err != nil {
		t.Fatalf("submit: %v", err)
	}
	pool, err := memory.NewPool(memory.DefaultPoolConfig())
	if err != nil {
		t.Fatalf("pool: %v", err)
	}
	defer pool.Close()

	snap, err := CollectDiagnostics(DiagnosticsSources{
		Scheduler:     sched,
		Pool:          pool,
		CorrelationID: "req-diagnostics-1",
	})
	if err != nil {
		t.Fatalf("collect: %v", err)
	}
	if snap.CorrelationID != "req-diagnostics-1" {
		t.Fatalf("correlation_id = %q", snap.CorrelationID)
	}
	if snap.Scheduler == nil || snap.Scheduler.Submitted < 1 || snap.Scheduler.Completed < 1 {
		t.Fatalf("scheduler snapshot = %+v", snap.Scheduler)
	}
	if snap.Memory == nil || snap.Memory.Closed {
		t.Fatalf("memory snapshot = %+v", snap.Memory)
	}
	data, err := snap.JSON()
	if err != nil {
		t.Fatalf("json: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("decode snapshot json: %v", err)
	}
	for _, key := range []string{"collected_utc", "correlation_id", "environment", "scheduler", "memory"} {
		if _, ok := decoded[key]; !ok {
			t.Fatalf("snapshot json missing %q: %s", key, data)
		}
	}
	// Snapshot hanya berisi hitungan dan metadata; tidak ada field payload.
	text := string(data)
	for _, banned := range []string{"payload", "prompt", "tensor_data", "weights"} {
		if strings.Contains(text, banned) {
			t.Fatalf("snapshot json contains %q: %s", banned, data)
		}
	}
}

func TestCollectDiagnosticsWithoutSources(t *testing.T) {
	snap, err := CollectDiagnostics(DiagnosticsSources{})
	if err != nil {
		t.Fatalf("collect: %v", err)
	}
	if snap.Scheduler != nil || snap.Memory != nil {
		t.Fatalf("expected omitted sections, got scheduler=%+v memory=%+v", snap.Scheduler, snap.Memory)
	}
	if snap.Environment.Backends == nil {
		t.Fatal("environment backends must be an (possibly empty) slice, not null")
	}
}

func TestCollectDiagnosticsRejectsInvalidCorrelationID(t *testing.T) {
	_, err := CollectDiagnostics(DiagnosticsSources{CorrelationID: "bad\nid"})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestValidateCorrelationID(t *testing.T) {
	valid := []string{"", "req-1", "a.b_c:1", strings.Repeat("x", MaxCorrelationIDLength)}
	for _, id := range valid {
		if err := ValidateCorrelationID(id); err != nil {
			t.Fatalf("valid %q: %v", id, err)
		}
	}
	invalid := []string{"bad\nid", "bad\rid", "bad\x7fid", " lead", "trail ", strings.Repeat("x", MaxCorrelationIDLength+1)}
	for _, id := range invalid {
		if err := ValidateCorrelationID(id); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("invalid %q: expected ErrInvalidArgument, got %v", id, err)
		}
	}
}

func TestNewCorrelationID(t *testing.T) {
	first, err := NewCorrelationID()
	if err != nil {
		t.Fatalf("new: %v", err)
	}
	second, err := NewCorrelationID()
	if err != nil {
		t.Fatalf("new: %v", err)
	}
	if len(first) != 32 || first == second {
		t.Fatalf("ids = %q, %q", first, second)
	}
	if err := ValidateCorrelationID(first); err != nil {
		t.Fatalf("generated id must validate: %v", err)
	}
}

func TestCorrelationIDContextRoundTrip(t *testing.T) {
	ctx := context.Background()
	if got := CorrelationIDFromContext(ctx); got != "" {
		t.Fatalf("empty ctx = %q", got)
	}
	withID, err := WithCorrelationID(ctx, "req-42")
	if err != nil {
		t.Fatalf("with: %v", err)
	}
	if got := CorrelationIDFromContext(withID); got != "req-42" {
		t.Fatalf("round trip = %q", got)
	}
	if _, err := WithCorrelationID(ctx, "bad\nid"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid ctx id: %v", err)
	}
	if _, err := WithCorrelationID(ctx, ""); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty ctx id: %v", err)
	}
}
