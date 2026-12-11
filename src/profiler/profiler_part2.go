package profiler

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
)

// Execute mengukur satu operasi lalu meneruskan panggilan ke executor asli.
func (e *Executor) Execute(ctx context.Context, step *compiler.ExecutionStep, inputs map[compiler.ValueID]any, outputs map[compiler.ValueID]any) error {
	if e == nil || e.inner == nil {
		return fmt.Errorf("%w: nil profiler executor", errs.ErrInvalidArgument)
	}
	if step == nil {
		return fmt.Errorf("%w: nil execution step", errs.ErrInvalidArgument)
	}
	inner := e.inner
	index := -1
	if mapped, ok := inner.index[step.ID]; ok {
		index = mapped
	}
	before := snapshotMemory(inner.memory)
	start := time.Now()
	err := inner.next.Execute(ctx, step, inputs, outputs)
	duration := time.Since(start)
	after := snapshotMemory(inner.memory)
	record := TimedStep{
		Index:    index,
		ID:       int64(step.ID),
		Op:       string(step.Op),
		Duration: duration,
		Before:   before,
		After:    after,
	}
	if err != nil {
		record.Error = truncate(err.Error(), LimitDetailBytes)
	}
	inner.mu.Lock()
	if len(inner.steps) < LimitSteps {
		inner.steps = append(inner.steps, record)
	} else {
		inner.truncated = true
	}
	inner.mu.Unlock()
	return err
}

func snapshotMemory(source MemorySource) *MemorySnapshot {
	if source == nil {
		return nil
	}
	snapshot := source.Snapshot()
	return &snapshot
}

func truncate(value string, limit int) string {
	if len(value) <= limit {
		return value
	}
	return value[:limit]
}

// Report mengembalikan salinan hasil pengukuran hingga saat ini.
func (e *Executor) Report() RunReport {
	if e == nil || e.inner == nil {
		return RunReport{
			Plan:     PlanReport{Steps: []StepReport{}, Values: []ValueReport{}, Problems: []Problem{}},
			Steps:    []TimedStep{},
			Problems: []Problem{},
		}
	}
	inner := e.inner
	inner.mu.Lock()
	steps := append([]TimedStep(nil), inner.steps...)
	if steps == nil {
		steps = []TimedStep{}
	}
	truncated := inner.truncated
	inner.mu.Unlock()

	total := time.Duration(0)
	failures := 0
	for _, step := range steps {
		total += step.Duration
		if step.Error != "" {
			failures++
		}
	}
	problems := append([]Problem(nil), inner.problems...)
	if truncated {
		problems = appendProblem(problems, ProblemPlanTruncated,
			fmt.Sprintf("profiler records truncated to %d steps", LimitSteps))
	}
	sortProblems(problems)
	return RunReport{
		Plan:     clonePlan(inner.plan),
		Steps:    steps,
		Duration: total,
		Errors:   failures,
		Problems: problems,
	}
}

func clonePlan(report PlanReport) PlanReport {
	clone := report
	clone.Steps = append([]StepReport(nil), report.Steps...)
	if clone.Steps == nil {
		clone.Steps = []StepReport{}
	}
	clone.Values = append([]ValueReport(nil), report.Values...)
	if clone.Values == nil {
		clone.Values = []ValueReport{}
	}
	clone.Problems = append([]Problem(nil), report.Problems...)
	if clone.Problems == nil {
		clone.Problems = []Problem{}
	}
	for i := range clone.Steps {
		clone.Steps[i].Inputs = cloneInt64(report.Steps[i].Inputs)
		clone.Steps[i].Outputs = cloneInt64(report.Steps[i].Outputs)
	}
	for i := range clone.Values {
		clone.Values[i].Shape = cloneInt64(report.Values[i].Shape)
		clone.Values[i].Consumers = cloneInt64(report.Values[i].Consumers)
	}
	return clone
}
