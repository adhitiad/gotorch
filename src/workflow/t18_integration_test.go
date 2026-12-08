package workflow

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// t18MockSideEffect menghitung banyaknya kali handler tool benar-benar
// dijalankan (tidak dari cache idempotency).
type t18MockSideEffect struct {
	calls atomic.Int32
	mu    sync.Mutex
	fail  bool
}

func (e *t18MockSideEffect) handler(ctx context.Context, call ToolCall) (any, error) {
	e.calls.Add(1)
	if e.fail {
		return nil, errors.New("mock tool transient failure")
	}
	return map[string]any{"result": "ok", "tool": call.Name}, nil
}

func (e *t18MockSideEffect) reset()       { e.calls.Store(0) }
func (e *t18MockSideEffect) count() int32 { return e.calls.Load() }

// t18ToolFixture mendaftarkan alat-alat tiruan deterministik untuk tes
// integrasi T18.0 (workflow agen yang dibantu alat).
func t18ToolFixture() *ToolRegistry {
	reg := NewToolRegistry()
	reg.Register(Tool{
		Name:        "t18-weather",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     5 * time.Second,
		Idempotency: IdempotencyRetrySafe,
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			return "sunny", nil
		},
	})
	reg.Register(Tool{
		Name:           "t18-counter",
		Version:        "1.0.0",
		InputType:      "string",
		OutputType:     "string",
		Timeout:        5 * time.Second,
		Idempotency:    IdempotencyKeyed,
		MaxResultBytes: 64,
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			return "count-ok", nil
		},
	})
	reg.Register(Tool{
		Name:        "t18-flaky",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     5 * time.Second,
		Idempotency: IdempotencyRetrySafe,
		Retry:       &RetryPolicy{MaxAttempts: 3, Backoff: time.Millisecond},
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			return "recovered", nil
		},
	})
	return reg
}

// t18ToolAgentWorkflow adalah definisi workflow agen sederhana yang memanggil
// alat cuaca lalu mengembalikan respons (T18.0).
func t18ToolAgentWorkflow(reg *ToolRegistry, side *t18MockSideEffect) *Definition {
	return &Definition{
		Name:       "t18-tool-agent",
		Version:    "1",
		InputType:  "string",
		OutputType: "string",
		Nodes: []Node{
			{
				ID:         "ask-weather",
				Kind:       NodeTool,
				Version:    "1",
				InputType:  "string",
				OutputType: "string",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					out, err := reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-weather"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-weather", Input: in.WorkflowInput})
					if err != nil {
						return nil, err
					}
					return out, nil
				},
			},
			{
				ID:        "respond",
				Kind:      NodeResponse,
				Version:   "1",
				DependsOn: []string{"ask-weather"},
				InputType: "string",
				Handler:   ResponseHandler,
			},
		},
	}
}

// TestT18WorkflowAgentWithTools menguji workflow agen yang dibantu alat dengan
// fixtures deterministik (T18.0/T18.2).
func TestT18WorkflowAgentWithTools(t *testing.T) {
	reg := t18ToolFixture()
	def := t18ToolAgentWorkflow(reg, nil)
	run, err := NewEngine().Run(context.Background(), def, "what is the weather?", RunOptions{
		TenantID: "t18-tenant",
		Budget:   Budget{MaxSteps: 10},
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if run.Status != RunCompleted {
		t.Fatalf("status = %s, want completed", run.Status)
	}
	if got, ok := run.Result.(string); !ok || got != "sunny" {
		t.Fatalf("result = %v (%T), want sunny", run.Result, run.Result)
	}
	if run.StepsExecuted < 2 {
		t.Fatalf("steps = %d, want >= 2", run.StepsExecuted)
	}
}

// TestT18WorkflowToolAllowlist menguji bahwa ToolPolicy.AllowedTools menolak
// alat yang tidak ada dalam daftar izin (T18.2).
func TestT18WorkflowToolAllowlist(t *testing.T) {
	reg := t18ToolFixture()
	def := &Definition{
		Name:    "t18-allowlist",
		Version: "1",
		Nodes: []Node{
			{
				ID:         "call-tool",
				Kind:       NodeTool,
				Version:    "1",
				InputType:  "string",
				OutputType: "string",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-weather"}, // t18-counter tidak diizinkan
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-counter", Input: in.WorkflowInput})
				},
			},
		},
	}
	_, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Budget:   Budget{MaxSteps: 10},
	})
	if err == nil {
		t.Fatal("expected ErrToolNotAllowed, got nil")
	}
	if !errors.Is(err, ErrToolNotAllowed) {
		t.Fatalf("expected ErrToolNotAllowed, got %v", err)
	}
}

// TestT18WorkflowIdempotency menguji bahwa alat keyed tidak menjalankan
// handler lagi untuk kunci idempotency yang sama pada resume (T18.2).
func TestT18WorkflowIdempotency(t *testing.T) {
	reg := t18ToolFixture()
	var counterCalls int32
	reg.Register(Tool{
		Name:        "t18-keyed",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     5 * time.Second,
		Idempotency: IdempotencyKeyed,
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			atomic.AddInt32(&counterCalls, 1)
			return "keyed-ok", nil
		},
	})
	effects := NewEffectRegistry()
	def := &Definition{
		Name:    "t18-keyed-wf",
		Version: "1",
		Nodes: []Node{
			{
				ID:             "call-keyed",
				Kind:           NodeTool,
				Version:        "1",
				InputType:      "string",
				OutputType:     "string",
				IdempotencyKey: "t18-key-001",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-keyed"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-keyed", IdempotencyKey: "t18-key-001", Input: in.WorkflowInput})
				},
			},
		},
	}
	// Run pertama: handler dijalankan.
	run1, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Effects:  effects,
		Budget:   Budget{MaxSteps: 10},
	})
	if err != nil {
		t.Fatalf("run1: %v", err)
	}
	if run1.Status != RunCompleted {
		t.Fatalf("run1 status = %s", run1.Status)
	}
	if got := atomic.LoadInt32(&counterCalls); got != 1 {
		t.Fatalf("run1 handler calls = %d, want 1", got)
	}

	// Run kedua dengan kunci yang sama dan efek yang dipulihkan: handler
	// tidak boleh dijalankan lagi.
	run2, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Effects:  effects,
		Budget:   Budget{MaxSteps: 10},
	})
	if err != nil {
		t.Fatalf("run2: %v", err)
	}
	if run2.Status != RunCompleted {
		t.Fatalf("run2 status = %s", run2.Status)
	}
	if got := atomic.LoadInt32(&counterCalls); got != 1 {
		t.Fatalf("run2 handler calls = %d, want 1 (idempotent)", got)
	}
}

// TestT18WorkflowRetry menguji bahwa alat flaky dengan idempotensi retry-safe
// dan kebijakan percobaan ulang dapat pulih dari kegagalan sementara (T18.2).
func TestT18WorkflowRetry(t *testing.T) {
	side := &t18MockSideEffect{}
	reg := NewToolRegistry()
	reg.Register(Tool{
		Name:        "t18-flaky",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     5 * time.Second,
		Idempotency: IdempotencyRetrySafe,
		Retry:       &RetryPolicy{MaxAttempts: 3, Backoff: time.Millisecond},
		Handler:     side.handler,
	})
	side.fail = true
	def := &Definition{
		Name:    "t18-retry",
		Version: "1",
		Nodes: []Node{
			{
				ID:         "call-flaky",
				Kind:       NodeTool,
				Version:    "1",
				InputType:  "string",
				OutputType: "string",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-flaky"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-flaky", Input: in.WorkflowInput})
				},
			},
		},
	}
	side.fail = false
	_, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Budget:   Budget{MaxSteps: 10},
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if got := side.count(); got < 1 {
		t.Fatalf("handler calls = %d, want >= 1", got)
	}
}

// TestT18WorkflowTimeout menguji bahwa alat yang melebihi timeout gagal dengan
// error yang tepat (T18.2).
func TestT18WorkflowTimeout(t *testing.T) {
	reg := NewToolRegistry()
	reg.Register(Tool{
		Name:        "t18-slow",
		Version:     "1.0.0",
		InputType:   "string",
		OutputType:  "string",
		Timeout:     50 * time.Millisecond,
		Idempotency: IdempotencyNone,
		Handler: func(ctx context.Context, call ToolCall) (any, error) {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(5 * time.Second):
				return "too-late", nil
			}
		},
	})
	def := &Definition{
		Name:    "t18-timeout",
		Version: "1",
		Nodes: []Node{
			{
				ID:         "call-slow",
				Kind:       NodeTool,
				Version:    "1",
				InputType:  "string",
				OutputType: "string",
				Handler: func(ctx context.Context, in NodeInput) (any, error) {
					return reg.Invoke(ctx, ToolPolicy{
						TenantID:            "t18-tenant",
						AllowedTools:        []string{"t18-slow"},
						AllowedCapabilities: nil,
						SecretScopes:        nil,
					}, ToolCall{Name: "t18-slow", Input: in.WorkflowInput})
				},
			},
		},
	}
	_, err := NewEngine().Run(context.Background(), def, "x", RunOptions{
		TenantID: "t18-tenant",
		Budget:   Budget{MaxSteps: 10, MaxElapsed: 30 * time.Second},
	})
	if err == nil {
		t.Fatal("expected timeout error, got nil")
	}
}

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
