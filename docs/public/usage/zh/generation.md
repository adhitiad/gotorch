# `generation` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/generation` · 迭代：the training and inference runtime

## 概述

`generation` 提供逐层 KV cache 的自回归解码、采样（greedy、top-k、top-p、penalty）以及可组合的停止条件。`forwardFn` 由调用方注入，因此本包不依赖特定模型架构。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctx := context.Background()
	config := generation.DefaultSamplingConfig()
	config.Temperature = 0.7
	config.TopK = 4
	config.Seed = 7
	if err := config.Validate; err != nil {
 panic(err)
	}

	cache := generation.NewKVCache(2)
	defer cache.Close()

	generator := generation.NewGenerator(
 func(ctx context.Context, inputIDs []int64, c *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
 logits, err := tensor.From([]float32{0.1, 0.6, 0.3}, 1, 3)
 if err != nil {
 return nil, nil, err
 }
 return logits, c, nil
 },
 config,
	)

	stop := generation.CompositeStopCondition(
 generation.StopOnMaxTokens(5),
 generation.StopOnToken(2),
	)
	results, err := generator.Generate(ctx, []int64{0}, stop)
	if err != nil {
 panic(err)
	}
	for _, result := range results {
 fmt.Println(result.TokenID, result.Token, result.LogProb)
	}
	fmt.Println("cache entries:", cache.Len()) // 0 karena forwardFn contoh tidak mengisi cache
}
```

## 契约

- `Generate` 每个 token 调用一次 `forwardFn`；`forwardFn` 返回 logits 和更新后的 cache。
- `KVCache` 每层保存一个 `KVCacheEntry`，并借用调用方的张量；不再使用时用 `Close` 关闭 cache。
- 使用 `NewKVCacheWithBudget` 时，每个已存储的层条目都会在共享的 `memory.Budget`（`MemoryKVCache`）上预留其 key+value 字节；替换、驱逐缩小、`Reset` 和 `Close` 会释放或缩小预留。由于 KV 缓存方法没有可供等待的调用方上下文，queue 策略的预算在构造时会被拒绝。
- `Reset` 清空 cache 内容但不关闭它；cache 可用于新的 prompt。
- `Temperature <= 0` 表示 greedy 解码。`TopK <= 0` 和 `TopP <= 0` 表示禁用。
- `StopCondition` 在每个 token 之后求值；`CompositeStopCondition` 在任一条件为 true 时停止。

## 限制

- `forwardFn` 是集成点；本包不实现模型 forward，也不实现 tokenizer。
- 尚无 beam search、speculative decoding 或向外部 writer 流式输出 token。
- 只有当 `forwardFn`/调用方提供时才有 token 字符串；generator 不加载词表。

## 参见

- [`inference` 包](inference.md)
- [`transformer` 包](transformer.md)
- [`tensor` 包](tensor.md)
