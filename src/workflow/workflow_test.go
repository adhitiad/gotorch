package workflow

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func testNode(id string, kind NodeKind, deps []string, h NodeFunc) Node {
	return Node{ID: id, Kind: kind, Version: "1", DependsOn: deps, Handler: h}
}

func identityHandler(ctx context.Context, in NodeInput) (any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return in.WorkflowInput, nil
}

func boolPtr(v bool) *bool { return &v }

func TestDefinitionValidate(t *testing.T) {
	identity := TransformFunc(func(in NodeInput) (any, error) { return in.WorkflowInput, nil })
	base := &Definition{
		Name: "wf", Version: "1",
		Nodes: []Node{
			testNode("a", NodeTransform, nil, identity),
			testNode("b", NodeTransform, []string{"a"}, identity),
		},
	}
	if err := base.Validate(); err != nil {
		t.Fatalf("base valid: %v", err)
	}

	cases := map[string]func(d *Definition){
		"nama kosong":        func(d *Definition) { d.Name = " " },
		"versi kosong":       func(d *Definition) { d.Version = "" },
		"tanpa node":         func(d *Definition) { d.Nodes = nil },
		"id duplikat":        func(d *Definition) { d.Nodes[1].ID = "a" },
		"kind tidak dikenal": func(d *Definition) { d.Nodes[0].Kind = "magic" },
		"versi node kosong":  func(d *Definition) { d.Nodes[0].Version = "" },
		"handler nil":        func(d *Definition) { d.Nodes[0].Handler = nil },
		"dependensi asing":   func(d *Definition) { d.Nodes[1].DependsOn = []string{"zzz"} },
		"dependensi diri":    func(d *Definition) { d.Nodes[0].DependsOn = []string{"a"} },
		"dependensi rangkap": func(d *Definition) {
			d.Nodes[1].DependsOn = []string{"a", "a"}
		},
		"siklus": func(d *Definition) {
			d.Nodes[0].DependsOn = []string{"b"}
		},
		"tipe tidak cocok": func(d *Definition) {
			d.Nodes[0].OutputType = "text"
			d.Nodes[1].InputType = "json"
		},
		"repeat nol": func(d *Definition) {
			d.Nodes[0].Repeat = &RepeatSpec{Count: 0}
		},
		"when tanpa nilai": func(d *Definition) {
			d.Nodes[1].When = "a"
		},
		"when bukan condition": func(d *Definition) {
			d.Nodes[1].When = "a"
			d.Nodes[1].WhenValue = boolPtr(true)
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			d := base.Clone()
			mutate(d)
			if err := d.Validate(); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}

	// When yang menunjuk node condition yang tidak ada di DependsOn.
	d := base.Clone()
	d.Nodes = append(d.Nodes, testNode("gate", NodeCondition, nil, ConditionFunc(func(in NodeInput) (bool, error) { return true, nil })))
	d.Nodes[1].When = "gate"
	d.Nodes[1].WhenValue = boolPtr(true)
	if err := d.Validate(); err == nil {
		t.Fatal("expected error: When node must be in DependsOn")
	}
}

func TestTopologicalOrderDeterministic(t *testing.T) {
	h := TransformFunc(func(in NodeInput) (any, error) { return 1, nil })
	def := &Definition{
		Name: "diamond", Version: "1",
		Nodes: []Node{
			testNode("d", NodeTransform, []string{"b", "c"}, h),
			testNode("z", NodeTransform, nil, h),
			testNode("c", NodeTransform, []string{"a"}, h),
			testNode("a", NodeTransform, nil, h),
			testNode("b", NodeTransform, []string{"a"}, h),
		},
	}
	order, err := TopologicalOrder(def)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"a", "b", "c", "d", "z"}
	if strings.Join(order, ",") != strings.Join(want, ",") {
		t.Fatalf("order=%v want %v", order, want)
	}
}

func TestEngineTransformChainAndTrace(t *testing.T) {
	inc := TransformFunc(func(in NodeInput) (any, error) { return in.WorkflowInput.(int) + 1, nil })
	dbl := TransformFunc(func(in NodeInput) (any, error) { return in.Inputs["inc"].(int) * 2, nil })
	def := &Definition{
		Name: "math", Version: "1", OutputType: "int",
		Nodes: []Node{
			testNode("inc", NodeTransform, nil, inc),
			testNode("dbl", NodeTransform, []string{"inc"}, dbl),
			testNode("resp", NodeResponse, []string{"dbl"}, ResponseHandler),
		},
	}
	def.Nodes[0].OutputType = "int"
	def.Nodes[1].InputType = "int"
	def.Nodes[1].OutputType = "int"
	def.Nodes[2].InputType = "int"

	var events int
	run, err := NewEngine().Run(context.Background(), def, 2, RunOptions{
		OnEvent: func(TraceEvent) { events++ },
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if run.Result != 6 {
		t.Fatalf("result=%v want 6", run.Result)
	}
	if run.StepsExecuted != 3 || run.Status != RunCompleted {
		t.Fatalf("steps=%d status=%s want 3/completed", run.StepsExecuted, run.Status)
	}
	if events != len(run.Trace) {
		t.Fatalf("events=%d trace=%d", events, len(run.Trace))
	}
}

func TestEngineConditionBranching(t *testing.T) {
	gate := ConditionFunc(func(in NodeInput) (bool, error) { return in.WorkflowInput.(int) > 3, nil })
	yes := testNode("yes", NodeTransform, []string{"gate"}, TransformFunc(func(in NodeInput) (any, error) { return "yes-text", nil }))
	yes.When = "gate"
	yes.WhenValue = boolPtr(true)
	no := testNode("no", NodeTransform, []string{"gate"}, TransformFunc(func(in NodeInput) (any, error) { return "no-text", nil }))
	no.When = "gate"
	no.WhenValue = boolPtr(false)
	def := &Definition{
		Name: "branch", Version: "1",
		Nodes: []Node{
			testNode("gate", NodeCondition, nil, gate),
			yes, no,
			testNode("resp", NodeResponse, []string{"yes", "no"}, ResponseHandler),
		},
	}
	def.Nodes[0].OutputType = "bool"
	engine := NewEngine()

	run, err := engine.Run(context.Background(), def, 5, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	m, ok := run.Result.(map[string]any)
	if !ok || m["yes"] != "yes-text" || m["no"] != nil {
		t.Fatalf("result=%v want yes branch", run.Result)
	}
	run2, err := engine.Run(context.Background(), def, 1, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	m2 := run2.Result.(map[string]any)
	if m2["no"] != "no-text" || m2["yes"] != nil {
		t.Fatalf("result2=%v want no branch", run2.Result)
	}
}

func TestEngineRepeatBoundedAndStepBudget(t *testing.T) {
	counter := TransformFunc(func(in NodeInput) (any, error) {
		if in.Previous == nil {
			return 1, nil
		}
		return in.Previous.(int) + 1, nil
	})
	node := testNode("count", NodeTransform, nil, counter)
	node.Repeat = &RepeatSpec{Count: 3}
	def := &Definition{Name: "counting", Version: "1", Nodes: []Node{node}}

	run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if run.Result != 3 || run.StepsExecuted != 3 {
		t.Fatalf("result=%v steps=%d want 3/3", run.Result, run.StepsExecuted)
	}

	run2, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxSteps: 2}})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("err=%v want ErrResourceExhausted", err)
	}
	if run2.StepsExecuted != 2 {
		t.Fatalf("steps=%d want 2 (budget pre-check)", run2.StepsExecuted)
	}
}

func TestEngineBudgets(t *testing.T) {
	modelNode := func(id string, deps []string) Node {
		return testNode(id, NodeModel, deps, TransformFunc(func(in NodeInput) (any, error) {
			return ModelResult{Value: "out", Tokens: 10}, nil
		}))
	}

	t.Run("model calls", func(t *testing.T) {
		def := &Definition{Name: "m", Version: "1", Nodes: []Node{
			modelNode("m1", nil),
			modelNode("m2", []string{"m1"}),
		}}
		run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxModelCalls: 1}})
		if !errors.Is(err, errs.ErrResourceExhausted) {
			t.Fatalf("err=%v want exhausted", err)
		}
		if run.ModelCalls != 1 {
			t.Fatalf("model calls=%d want 1", run.ModelCalls)
		}
	})

	t.Run("tokens", func(t *testing.T) {
		def := &Definition{Name: "m", Version: "1", Nodes: []Node{modelNode("m1", nil)}}
		run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxTokens: 5}})
		if !errors.Is(err, errs.ErrResourceExhausted) {
			t.Fatalf("err=%v want exhausted", err)
		}
		if run.TokensUsed != 10 {
			t.Fatalf("tokens=%d want 10", run.TokensUsed)
		}
	})

	t.Run("output bytes", func(t *testing.T) {
		big := testNode("big", NodeTransform, nil, TransformFunc(func(in NodeInput) (any, error) {
			return strings.Repeat("x", 100), nil
		}))
		def := &Definition{Name: "b", Version: "1", Nodes: []Node{big}}
		_, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxOutputBytes: 10}})
		if !errors.Is(err, errs.ErrResourceExhausted) {
			t.Fatalf("err=%v want exhausted", err)
		}
	})

	t.Run("elapsed", func(t *testing.T) {
		blocker := testNode("wait", NodeTransform, nil, func(ctx context.Context, in NodeInput) (any, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		})
		def := &Definition{Name: "w", Version: "1", Nodes: []Node{blocker}}
		run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxElapsed: 30 * time.Millisecond}})
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err=%v want DeadlineExceeded", err)
		}
		if run.Status != RunCancelled {
			t.Fatalf("status=%s want cancelled", run.Status)
		}
	})
}

func TestEngineParallelDeterministicAndConcurrencyLimit(t *testing.T) {
	var current atomic.Int64
	var maxSeen atomic.Int64
	slow := func(delta int) NodeFunc {
		return func(ctx context.Context, in NodeInput) (any, error) {
			cur := current.Add(1)
			for {
				old := maxSeen.Load()
				if cur <= old || maxSeen.CompareAndSwap(old, cur) {
					break
				}
			}
			defer current.Add(-1)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(20 * time.Millisecond):
			}
			return delta, nil
		}
	}
	sum := TransformFunc(func(in NodeInput) (any, error) {
		return in.Inputs["b"].(int) + in.Inputs["c"].(int), nil
	})
	def := &Definition{
		Name: "par", Version: "1",
		Nodes: []Node{
			testNode("a", NodeTransform, nil, identityHandler),
			testNode("b", NodeTransform, []string{"a"}, slow(1)),
			testNode("c", NodeTransform, []string{"a"}, slow(2)),
			testNode("d", NodeTransform, []string{"b", "c"}, sum),
		},
	}
	run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxConcurrent: 2}})
	if err != nil {
		t.Fatal(err)
	}
	if run.Result != 3 {
		t.Fatalf("result=%v want 3", run.Result)
	}
	if maxSeen.Load() > 2 {
		t.Fatalf("max concurrent=%d want <= 2", maxSeen.Load())
	}
	if maxSeen.Load() < 2 {
		t.Fatalf("max concurrent=%d want 2 (overlap expected)", maxSeen.Load())
	}
}

func TestEngineHandlerErrorStructured(t *testing.T) {
	sentinel := errors.New("boom")
	def := &Definition{
		Name: "err", Version: "1",
		Nodes: []Node{
			testNode("bad", NodeTransform, nil, TransformFunc(func(in NodeInput) (any, error) { return nil, sentinel })),
		},
	}
	run, err := NewEngine().Run(context.Background(), def, nil, RunOptions{})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err=%v want sentinel", err)
	}
	var runErr *RunError
	if !errors.As(err, &runErr) || runErr.NodeID != "bad" {
		t.Fatalf("runErr=%+v want node bad", runErr)
	}
	if run.Status != RunFailed {
		t.Fatalf("status=%s want failed", run.Status)
	}
	found := false
	for _, ev := range run.Trace {
		if ev.Phase == TraceError && ev.NodeID == "bad" {
			found = true
		}
	}
	if !found {
		t.Fatalf("trace missing error event: %+v", run.Trace)
	}
}

func TestEngineCancelledContext(t *testing.T) {
	calls := 0
	def := &Definition{
		Name: "c", Version: "1",
		Nodes: []Node{testNode("n", NodeTransform, nil, TransformFunc(func(in NodeInput) (any, error) {
			calls++
			return 1, nil
		}))},
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	run, err := NewEngine().Run(ctx, def, nil, RunOptions{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v want Canceled", err)
	}
	if calls != 0 {
		t.Fatalf("handler calls=%d want 0", calls)
	}
	if run.Status != RunCancelled {
		t.Fatalf("status=%s want cancelled", run.Status)
	}
}

func TestDefinitionCloneIsIndependent(t *testing.T) {
	when := true
	def := &Definition{
		Name: "wf", Version: "1",
		Nodes: []Node{{
			ID: "n", Kind: NodeTransform, Version: "1",
			DependsOn: []string{"x"}, WhenValue: &when, Repeat: &RepeatSpec{Count: 2},
			Handler: identityHandler,
		}},
	}
	clone := def.Clone()
	clone.Nodes[0].DependsOn[0] = "mutated"
	clone.Nodes[0].Repeat.Count = 99
	*clone.Nodes[0].WhenValue = false
	if def.Nodes[0].DependsOn[0] != "x" || def.Nodes[0].Repeat.Count != 2 || *def.Nodes[0].WhenValue != true {
		t.Fatal("clone berbagi state dengan definisi asal")
	}
}
