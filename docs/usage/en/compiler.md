# `compiler` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/compiler` · Phase: P7

## Summary

`compiler` builds a typed IR graph, performs validation and dtype/shape inference, constant folding, dead-code elimination, legal fusion, execution and memory planning, then runs the plan through `ExecutionEngine`.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
)

func main() {
	graph := compiler.NewGraph("contoh")
	left, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	right, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	add, err := graph.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		panic(err)
	}
	if _, err := graph.AddNode(compiler.OpOutput, add.Outputs[0]); err != nil {
		panic(err)
	}

	if err := graph.Validate(); err != nil {
		panic(err)
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		panic(err)
	}

	plan, err := compiler.NewExecutionPlan(graph, nil, 1)
	if err != nil {
		panic(err)
	}
	memoryPlan, err := compiler.NewMemoryPlan(graph, plan)
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.Len(), memoryPlan.PeakBytes(), memoryPlan.MaxAllocators())

	results, err := compiler.InferGraph(graph)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(results), graph.SortedNodeIDs())
	_ = context.Background()
}
```

## Contracts

- `Graph` is a DAG; every node and value receives a stable identity that is never reused.
- `Validate()` rejects invalid graphs with the sentinels `errs.ErrGraphCycle`, `ErrNodeNotFound`, `ErrValueNotFound`, or `ErrInvalidGraph`.
- `AssignInferredOutputs` fills in output dtypes/shapes according to operation rules; `InferGraph` returns details per value.
- `NewExecutionPlan` produces an immutable step sequence that is safe for concurrent reads; `maxWorkers` bounds parallelism.
- `ExecutionEngine.Run(ctx, results)` requires an `Executor` that binds steps to real tensor storage.
- Fusion happens only when `CanFuse`/`CanFuseNode` declares it legal.

## Limitations

- `compiler` does not replace `autograd`; it is an explicit graph path for execution, not automatic training.
- `Executor` is not a kernel implementation; it is the integration point to `compute` and `memory`.

## See also

- [Architecture](../../ARCHITECTURE.md)
- [`compute` package](compute.md) · [`memory` package](memory.md)
