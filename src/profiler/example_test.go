package profiler_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/profiler"
)

type noopExecutor struct{}

func (noopExecutor) Execute(ctx context.Context, _ *compiler.ExecutionStep, _ map[compiler.ValueID]any, _ map[compiler.ValueID]any) error {
	return ctx.Err()
}

func ExamplePlan() {
	graph := compiler.NewGraph("profiler-example")
	left, _ := graph.AddValue(dtype.Float32, []int64{2, 3})
	right, _ := graph.AddValue(dtype.Float32, []int64{2, 3})
	add, _ := graph.AddNode(compiler.OpAdd, left, right)
	if _, err := graph.AddNode(compiler.OpOutput, add.Outputs[0]); err != nil {
		panic(err)
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		panic(err)
	}
	plan, err := compiler.NewExecutionPlan(graph, compiler.NewKernelSelector(nil), 1)
	if err != nil {
		panic(err)
	}
	report, err := profiler.Plan(plan, nil)
	if err != nil {
		panic(err)
	}
	prof, err := profiler.NewExecutor(noopExecutor{}, report, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(report.Steps), report.TotalBytes, prof.Report().Errors)
	// Output: 2 48 0
}
