# `inference` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/inference` · 阶段：P8

## 概述

`inference` 提供 session 生命周期，用有限的 worker pool 并发服务请求。单请求使用 `Session`，由 `BatchInferFunc` 合并的请求使用 `BatchSession`。

## 用法

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main() {
	ctx := context.Background()

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
		value, ok := input.(int)
		if !ok {
			return nil, errors.New("input bukan int")
		}
		return value * value, nil
	})
	if err != nil {
		panic(err)
	}
	if err := session.Start(ctx); err != nil {
		panic(err)
	}
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
		panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status(), session.IsRunning(), session.Stats())

	if err := session.Stop(); err != nil {
		panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate(); err != nil {
		panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
		return inference.BatchResult{}, nil
	})
	if err != nil {
		panic(err)
	}
	defer batch.Close()
	fmt.Println(batch.Status())
}
```

## 契约

- `NewSession(maxWorkers, maxQueue, infer)` 会拒绝非法的 worker 数量或队列容量。
- `Start(ctx)` 必须在 `Submit` 之前调用；`Stop()` 和 `Close()` 是幂等的。
- `Submit` 返回结果 channel；调用方必须读取该 channel 或取消 `ctx`。
- `InferFunc` 在固定 worker pool 上运行。函数返回的错误通过 `Result.Err` 传递，而不是 panic。
- `BatchSession` 按 `BatchConfig` 将多个请求合并为一次 `BatchInferFunc` 调用。

## 限制

- session 不加载模型，也不做分词；二者由注入的 `infer`/`batchInfer` 负责。
- 结果 channel 并非无界缓冲；其容量跟随 `maxQueue`。
- 尚无请求优先级、单请求超时或内置延迟指标。

## 参见

- [`generation` 包](generation.md)
- [`training` 包](training.md)
- [`cmd/inference` 示例](cmd-inference.md)
