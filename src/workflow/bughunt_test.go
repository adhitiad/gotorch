package workflow

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Bug hunt E5: panggilan keyed konkuren dengan kunci sama tidak boleh
// mengeksekusi handler dua kali; yang kedua menunggu dan berbagi hasil.
func TestBughuntKeyedInvokeConcurrentDuplicatesRunOnce(t *testing.T) {
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	var calls atomic.Int32
	registry := NewToolRegistry()
	tool := validTool(func(_ context.Context, call ToolCall) (any, error) {
		calls.Add(1)
		select {
		case entered <- struct{}{}:
		default:
		}
		<-release
		return "done", nil
	})
	tool.Name = "pay-once"
	tool.Idempotency = IdempotencyKeyed
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"pay-once"}}
	call := ToolCall{Name: "pay-once", Input: "x", IdempotencyKey: "order-dup"}

	var wg sync.WaitGroup
	results := make([]any, 2)
	errs2 := make([]error, 2)
	for i := range results {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx], errs2[idx] = registry.Invoke(context.Background(), policy, call)
		}(i)
	}
	<-entered
	time.Sleep(100 * time.Millisecond) // kedua panggilan kini overlap
	close(release)
	wg.Wait()
	for i := range errs2 {
		if errs2[i] != nil || results[i] != "done" {
			t.Fatalf("invoke %d result=%v err=%v", i, results[i], errs2[i])
		}
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("handler calls=%d, want 1 (concurrent duplicates must share one execution)", got)
	}
}

// Bug hunt E1: cache hasil idempotensi tool berbatas; kunci tertua
// tereviktasi dan dieksekusi ulang, kunci terbaru tetap ter-cache.
func TestBughuntKeyedResultsCacheBounded(t *testing.T) {
	var calls atomic.Int32
	registry := NewToolRegistry()
	tool := validTool(func(_ context.Context, call ToolCall) (any, error) {
		calls.Add(1)
		return call.Input, nil
	})
	tool.Name = "bounded"
	tool.Idempotency = IdempotencyKeyed
	if err := registry.Register(tool); err != nil {
		t.Fatal(err)
	}
	policy := ToolPolicy{TenantID: "tenant-a", AllowedTools: []string{"bounded"}}
	invokeKey := func(key string) {
		t.Helper()
		if _, err := registry.Invoke(context.Background(), policy, ToolCall{Name: "bounded", Input: "x", IdempotencyKey: key}); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < maxToolIdempotentResults+76; i++ {
		invokeKey(fmt.Sprintf("k%d", i))
	}
	before := calls.Load()
	invokeKey("k0") // tertua: sudah tereviktasi -> eksekusi ulang
	if calls.Load() <= before {
		t.Fatal("oldest key replayed from unbounded cache; want eviction + re-execution")
	}
	before = calls.Load()
	invokeKey(fmt.Sprintf("k%d", maxToolIdempotentResults+75)) // terbaru: tetap ter-cache
	if calls.Load() != before {
		t.Fatal("newest key re-executed; want cache hit")
	}
}

// Bug hunt E7: EffectRegistry.Do konkuren dengan key sama mengeksekusi
// fn tepat sekali.
func TestBughuntEffectDoConcurrentRunsOnce(t *testing.T) {
	registry := NewEffectRegistry()
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	var calls atomic.Int32
	fn := func() error {
		calls.Add(1)
		select {
		case entered <- struct{}{}:
		default:
		}
		<-release
		return nil
	}
	var wg sync.WaitGroup
	executed := make([]bool, 2)
	errs2 := make([]error, 2)
	for i := range executed {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			executed[idx], errs2[idx] = registry.Do(context.Background(), "effect-key", fn)
		}(i)
	}
	<-entered
	time.Sleep(100 * time.Millisecond)
	close(release)
	wg.Wait()
	for i := range errs2 {
		if errs2[i] != nil {
			t.Fatalf("Do %d err=%v", i, errs2[i])
		}
	}
	if calls.Load() != 1 {
		t.Fatalf("fn calls=%d, want 1", calls.Load())
	}
	if executed[0] == executed[1] {
		t.Fatalf("executed flags=%v, want tepat satu true", executed)
	}
}

// Bug hunt E7/E1: committed effects berbatas FIFO.
func TestBughuntEffectCommitBounded(t *testing.T) {
	registry := NewEffectRegistry()
	for i := 0; i < maxCommittedEffects+10; i++ {
		registry.Commit(fmt.Sprintf("e%d", i))
	}
	if registry.Has("e0") {
		t.Fatal("oldest committed effect retained beyond bound")
	}
	if !registry.Has(fmt.Sprintf("e%d", maxCommittedEffects+9)) {
		t.Fatal("newest committed effect missing")
	}
}

// Bug hunt E6: akumulasi TokensUsed tidak boleh overflow melewati
// pemeriksaan budget (wrap negatif) — token kedua raksasa harus
// ditolak sebagai overflow, bukan lulus diam-diam.
func TestBughuntTokenAccountingOverflowRejected(t *testing.T) {
	modelNode := func(id string, deps []string, tokens int64) Node {
		return testNode(id, NodeModel, deps, TransformFunc(func(NodeInput) (any, error) {
			return ModelResult{Value: "out", Tokens: tokens}, nil
		}))
	}
	def := &Definition{Name: "overflow", Version: "1", Nodes: []Node{
		modelNode("m1", nil, 60),
		modelNode("m2", []string{"m1"}, 1<<62),
		modelNode("m3", []string{"m2"}, 1<<62),
	}}
	run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxTokens: 100}})
	if err == nil {
		t.Fatalf("overflowing token accounting accepted, run=%+v", run)
	}
	if run != nil && run.TokensUsed < 0 {
		t.Fatalf("TokensUsed wrapped negative: %d (err=%v)", run.TokensUsed, err)
	}
}
