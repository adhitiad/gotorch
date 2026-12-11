package workflow

import (
	"context"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestT18WorkflowOutputLimit menguji bahwa hasil alat yang melebihi
// MaxResultBytes ditolak (T18.2).
func TestT18WorkflowOutputLimit(t *testing.T) {
	reg := t18ToolFixture()
	// t18-counter sudah terdaftar dengan MaxResultBytes=64 dan handler
	// mengembalikan "count-ok" (8 byte, di bawah batas). Untuk memicu batas,
	// daftarkan ulang alat dengan handler yang mengembalikan payload besar.
	reg.Register(Tool{
		Name:           "t18-big",
		Version:        "1.0.0",
		InputType:      "string",
		OutputType:     "string",
		Timeout:        5 * time.Second,
		Idempotency:    IdempotencyNone,
		MaxResultBytes: 16,
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			return string(make([]byte, 100)), nil
		},
	})
	def := &Definition{
		Name:    "t18-output-limit",
		Version: "1",
		Nodes: []Node{
			{
				ID:         "call-big",
				Kind:       NodeTool,
				Version:    "1",
				InputType:  "string",
				OutputType: "string",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-big"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-big", Input: in.WorkflowInput})
				},
			},
		},
	}
	_, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Budget:   Budget{MaxSteps: 10},
	})
	if err == nil {
		t.Fatal("expected output limit error, got nil")
	}
}

// TestT18WorkflowPauseResume menguji jeda dan resumusi tanpa mengulang efek
// samping yang sudah terselesaikan (T18.2).
func TestT18WorkflowPauseResume(t *testing.T) {
	side := &t18MockSideEffect{}
	reg := NewToolRegistry()
	reg.Register(Tool{
		Name:        "t18-effect",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     5 * time.Second,
		Idempotency: IdempotencyKeyed,
		Handler:     side.handler,
	})
	effects := NewEffectRegistry()
	def := &Definition{
		Name:    "t18-pause",
		Version: "1",
		Nodes: []Node{
			{
				ID:             "do-effect",
				Kind:           NodeTool,
				Version:        "1",
				InputType:      "string",
				OutputType:     "string",
				IdempotencyKey: "t18-effect-key",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-effect"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-effect", IdempotencyKey: "t18-effect-key", Input: in.WorkflowInput})
				},
			},
			{
				ID:        "respond",
				Kind:      NodeResponse,
				Version:   "1",
				DependsOn: []string{"do-effect"},
				InputType: "string",
				Handler:   ResponseHandler,
			},
		},
	}
	// Run pertama jeda setelah 1 langkah (setelah node do-effect).
	run1, runState1, err := NewEngine().Start(context.Background(), def, "x", RunOptions{
		TenantID:        "t18-tenant",
		Effects:         effects,
		Budget:          Budget{MaxSteps: 10},
		PauseAfterSteps: 1,
	})
	if err != nil {
		t.Fatalf("run1: %v", err)
	}
	if run1.Status != RunPaused {
		t.Fatalf("run1 status = %s, want paused", run1.Status)
	}
	if got := side.count(); got != 1 {
		t.Fatalf("run1 handler calls = %d, want 1", got)
	}

	// Resume: efek samping yang sudah selesai tidak boleh diulang.
	run2, _, err := NewEngine().Resume(context.Background(), def, "x", runState1, RunOptions{
		TenantID: "t18-tenant",
		Effects:  effects,
		Budget:   Budget{MaxSteps: 10},
	})
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	if run2.Status != RunCompleted {
		t.Fatalf("run2 status = %s, want completed", run2.Status)
	}
	if got := side.count(); got != 1 {
		t.Fatalf("after resume handler calls = %d, want 1 (no repeat)", got)
	}
}

var _ = errs.ErrInvalidArgument
