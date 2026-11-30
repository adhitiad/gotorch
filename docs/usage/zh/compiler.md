# `compiler` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/compiler` · 阶段：P7

## 概述

`compiler` 构建带类型的 IR 图，执行校验与 dtype/shape 推断、常量折叠、死代码消除、合法 fusion、执行与内存规划，然后通过 `ExecutionEngine` 运行计划。

## 用法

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

## 契约

- `Graph` 是 DAG；每个 node 和 value 都有不会被复用的稳定标识。
- `Validate()` 会拒绝非法图，并返回哨兵错误 `errs.ErrGraphCycle`、`ErrNodeNotFound`、`ErrValueNotFound` 或 `ErrInvalidGraph`。
- `AssignInferredOutputs` 按算子规则填充输出的 dtype/shape；`InferGraph` 返回每个 value 的详细信息。
- `NewExecutionPlan` 生成不可变且可并发读取的步骤序列；`maxWorkers` 限制并行度。
- `ExecutionEngine.Run(ctx, results)` 需要能把步骤绑定到真实张量存储的 `Executor`。
- 只有 `CanFuse`/`CanFuseNode` 判定合法时才会进行 fusion。

## 限制

- `compiler` 不替代 `autograd`；它是显式图执行路径，而非自动训练。
- `Executor` 不是 kernel 实现；它是接入 `compute` 和 `memory` 的集成点。

## 参见

- [架构说明](../../ARCHITECTURE.md)
- [`compute` 包](compute.md) · [`memory` 包](memory.md)
