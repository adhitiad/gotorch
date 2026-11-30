package profiler

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

type recordingExecutor struct {
	err error
}

func (e recordingExecutor) Execute(_ context.Context, _ *compiler.ExecutionStep, _ map[compiler.ValueID]any, _ map[compiler.ValueID]any) error {
	time.Sleep(time.Microsecond)
	return e.err
}

func buildPlan(t *testing.T) (*compiler.ExecutionPlan, *compiler.MemoryPlan) {
	t.Helper()
	graph := compiler.NewGraph("profiler-test")
	left, err := graph.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue left: %v", err)
	}
	right, err := graph.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue right: %v", err)
	}
	add, err := graph.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	mul, err := graph.AddNode(compiler.OpMul, add.Outputs[0], right)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := graph.AddNode(compiler.OpOutput, mul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := compiler.NewExecutionPlan(graph, compiler.NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	memoryPlan, err := compiler.NewMemoryPlan(graph, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	return plan, memoryPlan
}

func TestPlanHasCorrectStepAndMemoryEstimate(t *testing.T) {
	plan, memoryPlan := buildPlan(t)
	report, err := Plan(plan, memoryPlan)
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if len(report.Steps) != 3 {
		t.Fatalf("len(steps) = %d, want 3", len(report.Steps))
	}
	if len(report.Values) != 3 {
		t.Fatalf("len(values) = %d, want 3", len(report.Values))
	}
	if report.TotalBytes != 72 {
		t.Fatalf("TotalBytes = %d, want 72", report.TotalBytes)
	}
	if report.Values[0].Bytes != 24 {
		t.Fatalf("first value bytes = %d, want 24", report.Values[0].Bytes)
	}
	if report.Steps[0].Op != string(compiler.OpAdd) {
		t.Fatalf("first step op = %q, want add", report.Steps[0].Op)
	}
	if report.Steps[0].Backend != "reference" {
		t.Fatalf("first step backend = %q, want reference", report.Steps[0].Backend)
	}
	if len(report.Problems) == 0 {
		t.Fatal("expected documentation problems")
	}
}

func TestPlanNilRejected(t *testing.T) {
	report, err := Plan(nil, nil)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Plan(nil) error = %v, want ErrInvalidArgument", err)
	}
	if len(report.Steps) != 0 || len(report.Values) != 0 {
		t.Fatal("nil plan should produce empty report")
	}
}

func TestPlanWithoutMemoryPlan(t *testing.T) {
	plan, _ := buildPlan(t)
	report, err := Plan(plan, nil)
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	for _, step := range report.Steps {
		if step.AllocatorID != -1 || step.LiveFrom != -1 {
			t.Fatalf("step %d should have no allocator metadata", step.Index)
		}
	}
	if report.MaxAllocators != 0 {
		t.Fatalf("MaxAllocators = %d, want 0", report.MaxAllocators)
	}
}

func TestPlanTruncatesLongGraph(t *testing.T) {
	graph := compiler.NewGraph("long")
	first, err := graph.AddValue(dtype.Float32, []int64{1})
	if err != nil {
		t.Fatal(err)
	}
	current := first
	for i := 0; i < LimitSteps+1; i++ {
		next, err := graph.AddNode(compiler.OpAdd, current, first)
		if err != nil {
			t.Fatal(err)
		}
		current = next.Outputs[0]
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		t.Fatal(err)
	}
	plan, err := compiler.NewExecutionPlan(graph, compiler.NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	report, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Steps) != LimitSteps {
		t.Fatalf("len(steps) = %d, want %d", len(report.Steps), LimitSteps)
	}
	found := false
	for _, problem := range report.Problems {
		if problem.Code == ProblemPlanTruncated {
			found = true
		}
	}
	if !found {
		t.Fatal("missing plan_truncated problem")
	}
}

func TestExecutorRecordsDurationAndMemory(t *testing.T) {
	plan, _ := buildPlan(t)
	planReport, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	counter := 0
	memorySource := FuncSource(func() MemorySnapshot {
		counter++
		return MemorySnapshot{ActiveBytes: int64(counter * 8), PeakBytes: 64, ActiveBuffers: int64(counter)}
	})
	prof, err := NewExecutor(recordingExecutor{}, planReport, memorySource)
	if err != nil {
		t.Fatalf("NewExecutor: %v", err)
	}
	step := plan.Steps()[0]
	if err := prof.Execute(context.Background(), &step, nil, nil); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	report := prof.Report()
	if len(report.Steps) != 1 {
		t.Fatalf("len(report.Steps) = %d, want 1", len(report.Steps))
	}
	record := report.Steps[0]
	if record.Duration <= 0 {
		t.Fatalf("duration = %v, want positive", record.Duration)
	}
	if record.Before == nil || record.After == nil {
		t.Fatal("expected before and after memory snapshots")
	}
	if record.After.ActiveBytes <= record.Before.ActiveBytes {
		t.Fatalf("after bytes %d should exceed before %d", record.After.ActiveBytes, record.Before.ActiveBytes)
	}
	if report.Duration != record.Duration {
		t.Fatalf("report duration = %v, step duration = %v", report.Duration, record.Duration)
	}
}

func TestExecutorRecordsError(t *testing.T) {
	plan, _ := buildPlan(t)
	planReport, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := errors.New("boom")
	prof, err := NewExecutor(recordingExecutor{err: want}, planReport, nil)
	if err != nil {
		t.Fatal(err)
	}
	step := plan.Steps()[0]
	if err := prof.Execute(context.Background(), &step, nil, nil); !errors.Is(err, want) {
		t.Fatalf("Execute error = %v, want %v", err, want)
	}
	report := prof.Report()
	if report.Errors != 1 || report.Steps[0].Error != "boom" {
		t.Fatalf("report = %+v, want one recorded error", report)
	}
	found := false
	for _, problem := range report.Problems {
		if problem.Code == ProblemMemoryUnavailable {
			found = true
		}
	}
	if !found {
		t.Fatal("missing memory_unavailable problem")
	}
}

func TestExecutorNilInputsRejected(t *testing.T) {
	plan, _ := buildPlan(t)
	planReport, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewExecutor(nil, planReport, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewExecutor(nil) error = %v", err)
	}
	prof, err := NewExecutor(recordingExecutor{}, planReport, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := prof.Execute(context.Background(), nil, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Execute(nil step) error = %v", err)
	}
}

func TestExecutorConcurrentUse(t *testing.T) {
	plan, _ := buildPlan(t)
	planReport, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	prof, err := NewExecutor(recordingExecutor{}, planReport, nil)
	if err != nil {
		t.Fatal(err)
	}
	steps := plan.Steps()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			step := steps[i%len(steps)]
			if err := prof.Execute(context.Background(), &step, nil, nil); err != nil {
				t.Errorf("Execute: %v", err)
			}
			_ = prof.Report()
		}(i)
	}
	wg.Wait()
	if got := len(prof.Report().Steps); got != 8 {
		t.Fatalf("len(steps) = %d, want 8", got)
	}
}

func TestReportIsIndependentSnapshot(t *testing.T) {
	plan, _ := buildPlan(t)
	planReport, err := Plan(plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	prof, err := NewExecutor(recordingExecutor{}, planReport, nil)
	if err != nil {
		t.Fatal(err)
	}
	step := plan.Steps()[0]
	if err := prof.Execute(context.Background(), &step, nil, nil); err != nil {
		t.Fatal(err)
	}
	first := prof.Report()
	first.Steps[0].Op = "mutated"
	first.Plan.Steps[0].Op = "mutated"
	if got := prof.Report().Steps[0].Op; got != string(compiler.OpAdd) {
		t.Fatalf("mutating report changed stored step to %q", got)
	}
	if got := prof.Report().Plan.Steps[0].Op; got != string(compiler.OpAdd) {
		t.Fatalf("mutating report changed stored plan to %q", got)
	}
}

func TestPoolSource(t *testing.T) {
	if _, err := NewPoolSource(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewPoolSource(nil) error = %v", err)
	}
	pool, err := memory.NewPool(memory.DefaultPoolConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	source, err := NewPoolSource(pool)
	if err != nil {
		t.Fatal(err)
	}
	snapshot := source.Snapshot()
	if snapshot.ActiveBytes < 0 || snapshot.PeakBytes < 0 {
		t.Fatalf("negative memory snapshot: %+v", snapshot)
	}
}

func TestTruncate(t *testing.T) {
	got := truncate("abcdef", 3)
	if got != "abc" {
		t.Fatalf("truncate = %q, want abc", got)
	}
	if got := truncate("abc", 3); got != "abc" {
		t.Fatalf("truncate = %q, want abc", got)
	}
}
