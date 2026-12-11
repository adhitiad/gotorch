# `data` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/data` · 迭代：the data engine

## 概述

`data` 包含 `Sample`、`Dataset`、`Sampler`、`Batch` 契约、transform、带有限预取的 `DataLoader`、LRU 缓存、JSONL/CSV 流式数据源、tokenizer（byte、BPE、WordPiece、Unigram）以及 SFT/DPO collator。

## 用法

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/data"
)

func main() {
	ctx := context.Background()

	a, err := data.NewSample(map[string]any{"text": "halo", "label": int64(1)})
	if err != nil {
 panic(err)
	}
	b, err := data.NewSample(map[string]any{"text": "dunia", "label": int64(0)})
	if err != nil {
 panic(err)
	}

	source := data.NewSliceSource([]data.Sample{a, b})
	dataset, err := data.NewSourceDataset(ctx, source, 2)
	if err != nil {
 panic(err)
	}
	defer dataset.Close()

	sampler, err := data.NewSequentialSampler(dataset.Len())
	if err != nil {
 panic(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
 panic(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 2, 4)
	if err != nil {
 panic(err)
	}

	iterator, err := loader.Iterate(ctx)
	if err != nil {
 panic(err)
	}
	defer iterator.Close()

	for {
 batch, err := iterator.Next(ctx)
 if errors.Is(err, io.EOF) {
 break
 }
 if err != nil {
 panic(err)
 }
 fmt.Println(batch.Len(), batch.Indices)
	}
}
```

## 契约

- `Sample` 在构造时复制字段 map；`Value` 返回借用值，`Clone` 创建副本。
- `Dataset.At(ctx, i)` 可安全并发读取，取消时返回 `ctx.Err`，`Close` 之后返回错误。
- `RandomSampler` 根据显式种子生成单个排列；不使用全局 RNG。
- `Batcher` 是无状态的：`KeepLast` 保留最后一个不满的 batch，`DropLast` 丢弃它。
- `DataLoader` 使用固定 worker 数量和队列容量；`Close` 取消并 join 所有 goroutine。
- tokenizer 是确定性的，支持 `EncodeBatch`、特殊 token 和上下文取消。

## 限制

- `Source` 仅支持顺序读取；`NewSourceDataset` 会按 `maxSamples` 上限进行物化。
- tokenizer 资源解析器支持其声明的格式；不支持的功能必须报错，而不能静默降级。

## 参见

- [the data engine 数据引擎](../../api/DATA_ENGINE.md)
- [`cmd/gotorch`](cmd-gotorch.md) · [`training` 包](training.md)
