package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func riskFreeDef() *Definition {
	return &Definition{
		Name: "streamdemo", Version: "1",
		Nodes: []Node{
			{
				ID: "up", Kind: NodeTransform, Version: "1", OutputType: "text",
				Handler: TransformFunc(func(in NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: NodeResponse, Version: "1", DependsOn: []string{"up"}, InputType: "text",
				Handler: ResponseHandler,
			},
		},
	}
}

func TestStreamEventsMatchTraceAndTerminal(t *testing.T) {
	ctx := context.Background()
	stream, err := NewEngine().Stream(ctx, riskFreeDef(), "hello", RunOptions{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	var streamed []TraceEvent
	for ev := range stream.Events {
		streamed = append(streamed, ev)
	}
	result := <-stream.Done
	if result.Err != nil {
		t.Fatalf("stream err: %v", result.Err)
	}
	run := result.Run
	if run == nil || run.Status != RunCompleted || run.Result != "hello!" {
		t.Fatalf("run=%+v", run)
	}
	if len(streamed) != len(run.Trace) {
		t.Fatalf("streamed=%d trace=%d", len(streamed), len(run.Trace))
	}
	for i, ev := range streamed {
		if ev.Seq != int64(i+1) {
			t.Fatalf("event %d seq=%d want %d", i, ev.Seq, i+1)
		}
	}
	last := streamed[len(streamed)-1]
	if last.Category != EventCategoryTerminal || last.Phase != TraceTerminal || last.Reason != string(RunCompleted) {
		t.Fatalf("last=%+v want terminal completed", last)
	}
	// Node kind membedakan model/retrieval/tool/transform dengan jelas.
	kinds := run.Inspect().EventsByKind
	if kinds[NodeTransform] == 0 || kinds[NodeResponse] == 0 {
		t.Fatalf("kinds=%v", kinds)
	}
}

func TestStreamCancelUnblocks(t *testing.T) {
	def := &Definition{
		Name: "blocker", Version: "1",
		Nodes: []Node{
			{
				ID: "wait", Kind: NodeModel, Version: "1",
				Handler: func(ctx context.Context, _ NodeInput) (any, error) {
					<-ctx.Done()
					return nil, ctx.Err()
				},
			},
		},
	}
	stream, err := NewEngine().Stream(context.Background(), def, nil, RunOptions{}, 1)
	if err != nil {
		t.Fatal(err)
	}
	stream.Cancel()
	stream.Cancel() // idempoten
	for range stream.Events {
	}
	result := <-stream.Done
	if result.Err == nil {
		t.Fatal("stream yang dibatalkan harus error")
	}
	if result.Run == nil || result.Run.Status != RunCancelled {
		t.Fatalf("run=%+v want cancelled", result.Run)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := NewEngine().Stream(nil, def, nil, RunOptions{}, 0); err == nil {
		t.Fatal("ctx nil harus error")
	}
}

func TestInspectRunAndDefinition(t *testing.T) {
	def := riskFreeDef()
	inspection, err := def.Inspect()
	if err != nil {
		t.Fatal(err)
	}
	if inspection.Nodes != 2 || len(inspection.Order) != 2 || len(inspection.Sinks) != 1 || inspection.Sinks[0] != "resp" {
		t.Fatalf("inspection=%+v", inspection)
	}
	run, err := NewEngine().Run(context.Background(), def, "hi", RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	summary := run.Inspect()
	if summary.TotalEvents != len(run.Trace) || summary.TerminalReason != string(RunCompleted) || summary.Paused {
		t.Fatalf("summary=%+v", summary)
	}
	if summary.EventsByCategory[EventCategoryTerminal] != 1 {
		t.Fatalf("categories=%v", summary.EventsByCategory)
	}
	if got := (*Run)(nil).Inspect(); got.TotalEvents != 0 || got.EventsByPhase == nil {
		t.Fatalf("nil inspect=%+v", got)
	}
	if _, err := (&Definition{}).Inspect(); err == nil {
		t.Fatal("definisi kosong harus gagal Inspect")
	}
}

func TestBudgetRejectionAndPausedEvents(t *testing.T) {
	// Budget steps: node kedua ditolak sebelum handler jalan.
	run, err := NewEngine().Run(context.Background(), riskFreeDef(), "x", RunOptions{Budget: Budget{MaxSteps: 1}})
	if err == nil || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("err=%v want resource exhausted", err)
	}
	foundBudget, foundTerminal := false, false
	for _, ev := range run.Trace {
		if ev.Category == EventCategoryBudget && ev.Reason == "budget_exceeded" {
			foundBudget = true
		}
		if ev.Category == EventCategoryTerminal && ev.Reason == string(RunFailed) {
			foundTerminal = true
		}
	}
	if !foundBudget || !foundTerminal {
		t.Fatalf("trace=%+v want budget+terminal failed", run.Trace)
	}

	// Pause: segmen pertama berakhir paused tanpa event terminal; resume
	// menyelesaikan run dengan terminal completed.
	engine := NewEngine()
	pausedRun, state, err := engine.Start(context.Background(), riskFreeDef(), "y", RunOptions{PauseAfterSteps: 1})
	if err != nil {
		t.Fatal(err)
	}
	if pausedRun.Status != RunPaused || !pausedRun.Inspect().Paused {
		t.Fatalf("paused=%+v", pausedRun.Inspect())
	}
	sawPaused := false
	for _, ev := range pausedRun.Trace {
		if ev.Phase == TracePaused {
			sawPaused = true
		}
		if ev.Category == EventCategoryTerminal {
			t.Fatalf("segmen paused tidak boleh punya terminal: %+v", ev)
		}
	}
	if !sawPaused {
		t.Fatalf("trace=%+v want paused event", pausedRun.Trace)
	}
	finalRun, _, err := engine.Resume(context.Background(), riskFreeDef(), "y", state, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if finalRun.Status != RunCompleted || finalRun.Inspect().TerminalReason != string(RunCompleted) {
		t.Fatalf("final=%+v", finalRun.Inspect())
	}
}

// TestTraceEventsRedactPayloads membuktikan permukaan log default tidak
// pernah memuat prompt/dokumen/argumen tool/rahasia/respons model, walau
// semuanya mengalir lewat workflow.
func TestTraceEventsRedactPayloads(t *testing.T) {
	const secretPrompt = "PROMPT-SECRET-XYZ"
	const secretArg = "TOOL-ARG-SECRET-XYZ"
	const secretOutput = "MODEL-OUTPUT-SECRET-XYZ"
	def := &Definition{
		Name: "redact", Version: "1",
		Nodes: []Node{
			{
				ID: "tool", Kind: NodeTool, Version: "1",
				Handler: TransformFunc(func(in NodeInput) (any, error) {
					_ = in.WorkflowInput
					return secretArg, nil
				}),
			},
			{
				ID: "model", Kind: NodeModel, Version: "1", DependsOn: []string{"tool"},
				Handler: TransformFunc(func(in NodeInput) (any, error) {
					return ModelResult{Value: secretOutput, Tokens: 7}, nil
				}),
			},
		},
	}
	run, err := NewEngine().Run(context.Background(), def, secretPrompt, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var surface strings.Builder
	raw, err := json.Marshal(run.Trace)
	if err != nil {
		t.Fatal(err)
	}
	surface.Write(raw)
	rawInspect, err := json.Marshal(run.Inspect())
	if err != nil {
		t.Fatal(err)
	}
	surface.Write(rawInspect)
	for _, ev := range run.Trace {
		surface.WriteString(ev.SafeLogLine())
		surface.WriteString("\n")
	}
	for _, secret := range []string{secretPrompt, secretArg, secretOutput} {
		if strings.Contains(surface.String(), secret) {
			t.Fatalf("permukaan log membocorkan %q:\n%s", secret, surface.String())
		}
	}
	// Result tetap tersedia bagi pemanggil (bukan log): redaksi hanya
	// berlaku untuk event/inspection.
	if run.Result != secretOutput {
		t.Fatalf("result=%v want output model bagi pemanggil", run.Result)
	}
}
