# Paket `compiler`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/compiler` · Fase: P7

## Ringkasan

`compiler` membangun graph IR bertipe, melakukan validasi dan inferensi dtype/shape, constant folding, dead-code elimination, fusi legal, perencanaan eksekusi dan memori, lalu menjalankan plan melalui `ExecutionEngine`.

## Pemakaian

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

## Kontrak

- `Graph` adalah DAG; setiap node dan value mendapat identitas stabil yang tidak dipakai ulang.
- `Validate()` menolak graph tidak valid dengan sentinel `errs.ErrGraphCycle`, `ErrNodeNotFound`, `ErrValueNotFound`, atau `ErrInvalidGraph`.
- `AssignInferredOutputs` mengisi dtype/shape output sesuai aturan operasi; `InferGraph` mengembalikan detail per value.
- `NewExecutionPlan` menghasilkan urutan langkah yang immutable dan aman dibaca bersamaan; `maxWorkers` membatasi paralelisme.
- `ExecutionEngine.Run(ctx, results)` membutuhkan `Executor` yang mengikat step ke storage tensor nyata.
- Fusi hanya terjadi bila `CanFuse`/`CanFuseNode` menyatakan legal.

## Batasan

- `compiler` tidak menggantikan `autograd`; ini jalur graf eksplisit untuk eksekusi, bukan pelatihan otomatis.
- `Executor` bukan implementasi kernel; ia adalah titik integrasi ke `compute` dan `memory`.

## Lihat juga

- [Arsitektur](../../ARCHITECTURE.md)
- [Paket `compute`](compute.md) · [Paket `memory`](memory.md)
