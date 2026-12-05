package compiler

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
)

type recordingExecutor struct {
	mu       sync.Mutex
	started  []NodeID
	cur      int
	maxCur   int
	delay    time.Duration
	failStep NodeID
	failErr  error
}

func (e *recordingExecutor) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	e.mu.Lock()
	e.cur++
	if e.cur > e.maxCur {
		e.maxCur = e.cur
	}
	e.started = append(e.started, step.ID)
	e.mu.Unlock()
	if e.delay > 0 {
		time.Sleep(e.delay)
	}
	e.mu.Lock()
	e.cur--
	e.mu.Unlock()
	if e.failErr != nil && step.ID == e.failStep {
		return e.failErr
	}
	for _, outID := range step.Outputs {
		outputs[outID] = step.ID
	}
	return nil
}

func (e *recordingExecutor) startedOrder() []NodeID {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]NodeID(nil), e.started...)
}

func positionOf(order []NodeID, id NodeID) int {
	for i, v := range order {
		if v == id {
			return i
		}
	}
	return -1
}

func buildT57BranchGraph(t *testing.T) (g *Graph, addID, mulID, joinID NodeID, aID, bID ValueID) {
	t.Helper()
	g = NewGraph("t57-branches")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	mul, err := g.AddNode(OpMul, a, b)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	join, err := g.AddNode(OpAdd, mul.Outputs[0], add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode join: %v", err)
	}
	if _, err := g.AddNode(OpOutput, join.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g, add.ID, mul.ID, join.ID, a.ID, b.ID
}

func TestExecutionPlanStepDependenciesMetadata(t *testing.T) {
	g, addID, mulID, joinID, _, _ := buildT57BranchGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	steps := plan.Steps()
	var join *ExecutionStep
	var addStep *ExecutionStep
	for i := range steps {
		switch steps[i].ID {
		case joinID:
			join = &steps[i]
		case addID:
			addStep = &steps[i]
		}
	}
	if join == nil || addStep == nil {
		t.Fatal("branch steps missing")
	}
	// Join inputs are (mul, add) in graph order.
	if len(join.Dependencies) != 2 || join.Dependencies[0] != mulID || join.Dependencies[1] != addID {
		t.Fatalf("join dependencies = %v, want [%d %d]", join.Dependencies, mulID, addID)
	}
	foundDependent := false
	for _, dependent := range addStep.Dependents {
		if dependent == joinID {
			foundDependent = true
		}
	}
	if !foundDependent {
		t.Fatalf("add dependents = %v, want join %d included", addStep.Dependents, joinID)
	}
	if join.Queue == "" {
		t.Fatal("step queue key is empty")
	}
	if join.SideEffects {
		t.Fatal("join step must not report side effects")
	}
}

func TestRunParallelMatchesSerialAndRespectsDependencies(t *testing.T) {
	g, addID, mulID, joinID, aID, bID := buildT57BranchGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}

	serialExec := &recordingExecutor{}
	serial := NewExecutionEngine(plan, serialExec)
	serial.SetInputValue(aID, struct{}{})
	serial.SetInputValue(bID, struct{}{})
	if err := serial.Run(context.Background(), nil); err != nil {
		t.Fatalf("serial Run: %v", err)
	}

	parallelExec := &recordingExecutor{}
	parallel := NewExecutionEngine(plan, parallelExec)
	parallel.SetInputValue(aID, struct{}{})
	parallel.SetInputValue(bID, struct{}{})
	if err := parallel.RunParallel(context.Background(), nil); err != nil {
		t.Fatalf("RunParallel: %v", err)
	}

	serialOut := serial.Outputs()
	parallelOut := parallel.Outputs()
	if len(serialOut) != len(parallelOut) {
		t.Fatalf("output counts serial=%d parallel=%d", len(serialOut), len(parallelOut))
	}
	for id, want := range serialOut {
		if parallelOut[id] != want {
			t.Fatalf("output %d serial=%v parallel=%v", id, want, parallelOut[id])
		}
	}
	order := parallelExec.startedOrder()
	if positionOf(order, joinID) < positionOf(order, addID) || positionOf(order, joinID) < positionOf(order, mulID) {
		t.Fatalf("join started before its dependencies: order=%v", order)
	}
}

func TestRunParallelBoundedWorkers(t *testing.T) {
	g := NewGraph("t57-workers")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	var last *Node
	for i := 0; i < 4; i++ {
		n, err := g.AddNode(OpRelu, a)
		if err != nil {
			t.Fatalf("AddNode relu %d: %v", i, err)
		}
		last = n
	}
	if _, err := g.AddNode(OpOutput, last.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	exec := &recordingExecutor{delay: 15 * time.Millisecond}
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(a.ID, struct{}{})
	if err := engine.RunParallel(context.Background(), nil); err != nil {
		t.Fatalf("RunParallel: %v", err)
	}
	exec.mu.Lock()
	maxCur := exec.maxCur
	exec.mu.Unlock()
	if maxCur > 2 {
		t.Fatalf("max concurrency = %d, want <= 2 workers", maxCur)
	}
	if maxCur < 2 {
		t.Fatalf("max concurrency = %d, want parallel execution to reach 2", maxCur)
	}
}

func TestRunParallelPreservesSideEffectOrder(t *testing.T) {
	g := NewGraph("t57-side-effects")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	se1, _ := g.AddNode(OpRelu, a)
	se1.Attrs[AttrSideEffect] = true
	se2, _ := g.AddNode(OpRelu, b)
	se2.Attrs[AttrSideEffect] = true
	join, err := g.AddNode(OpAdd, se1.Outputs[0], se2.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode join: %v", err)
	}
	if _, err := g.AddNode(OpOutput, join.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 4)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	for _, step := range plan.Steps() {
		if step.ID == se1.ID && !step.SideEffects {
			t.Fatal("se1 step must report side effects")
		}
		if step.ID == se2.ID && !step.SideEffects {
			t.Fatal("se2 step must report side effects")
		}
	}
	exec := &recordingExecutor{}
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(a.ID, struct{}{})
	engine.SetInputValue(b.ID, struct{}{})
	if err := engine.RunParallel(context.Background(), nil); err != nil {
		t.Fatalf("RunParallel: %v", err)
	}
	order := exec.startedOrder()
	if positionOf(order, se1.ID) < 0 || positionOf(order, se2.ID) < 0 || positionOf(order, se1.ID) > positionOf(order, se2.ID) {
		t.Fatalf("side-effect relative order changed: order=%v se1=%d se2=%d", order, se1.ID, se2.ID)
	}
}

func TestRunParallelFailurePropagation(t *testing.T) {
	g, addID, _, joinID, aID, bID := buildT57BranchGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	sentinel := errors.New("injected step failure")
	exec := &recordingExecutor{failStep: addID, failErr: sentinel}
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(aID, struct{}{})
	engine.SetInputValue(bID, struct{}{})
	err = engine.RunParallel(context.Background(), nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("RunParallel error = %v, want sentinel", err)
	}
	if positionOf(exec.startedOrder(), joinID) >= 0 {
		t.Fatal("dependent step executed after producer failure")
	}
}

func TestExplainCriticalPathAndFallbackReason(t *testing.T) {
	g := buildT53AddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	explanation := plan.Explain()
	if len(explanation.CriticalPath) != 3 {
		t.Fatalf("critical path = %v, want 3 steps (add, relu, output)", explanation.CriticalPath)
	}
	if len(plan.CriticalPath()) != 3 {
		t.Fatalf("CriticalPath() = %v, want 3 steps", plan.CriticalPath())
	}

	small := buildT53AddReluGraph(t)
	plan2, err := LowerGraph(small, NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference}), 1)
	if err != nil {
		t.Fatalf("LowerGraph simd-first: %v", err)
	}
	found := false
	for _, step := range plan2.Explain().Steps {
		if step.Op == OpAdd {
			found = true
			if step.FallbackReason == "" || !strings.Contains(step.FallbackReason, "fell back") {
				t.Fatalf("add fallback reason = %q, want explanation of SIMD->Reference fallback for tiny shape", step.FallbackReason)
			}
		}
	}
	if !found {
		t.Fatal("add step missing in explanation")
	}
	found = false
	for _, step := range plan2.ExplainDispatch().Steps {
		if step.Op == OpAdd && step.FallbackReason != "" {
			found = true
		}
	}
	if !found {
		t.Fatal("ExplainDispatch missing fallback reason for add step")
	}
}
