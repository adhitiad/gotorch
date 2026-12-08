# `rag` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/rag`

## 概述

`rag` 提供 RAG 的检索侧：带模型/版本/维度/度量元数据的嵌入契约、支持元数据过滤与
确定性排序的 Pure Go 精确向量索引（余弦/点积），以及先嵌入查询、搜索前检查兼容性、
强制显式检索预算的可选重排序 `Retriever`。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/rag"
)

func main() {
	idx, err := rag.NewExactIndex(2, rag.MetricCosine)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "a", Vector: []float32{1, 0}})
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "b", Vector: []float32{0, 1}})
	hits, err := idx.Search(ctx, []float32{1, 0}, rag.SearchOptions{TopK: 1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %.2f\n", hits[0].ID, hits[0].Score) // a 1.00
}
```

完整管道：实现 `rag.Embedder`（或使用 `rag.FuncEmbedder`），用 `rag.IndexTexts`
索引文本，并用 `rag.Retriever` 查询。

## 契约

- `EmbeddingMetadata`（模型、版本、维度、度量）会经过校验；与存储的维度/度量不兼容
  会在搜索**之前**失败。
- `ExactIndex` 在 upsert 和查询时都拒绝维度错误、非有限值，以及（余弦度量下）零向量。
  点积度量允许零向量。
- 结果确定性：分数降序，记录 ID 升序为决胜规则。`TopK` 为 0 时默认 10。
- 检索预算是显式的：`MaxTopK` 拒绝更大的请求，`MaxScanned` 拒绝超出扫描预算的
  候选集，而不是悄悄返回部分结果。
- `HashEmbedder` 仅是用于测试/夹具的确定性参考嵌入，不是语义嵌入模型。
- 摄取（`Ingest`/`DocumentStore`）仅接受受限的 UTF-8 纯文本和 Markdown，
  在任何嵌入之前强制执行来源/块/数量限制，并生成可由跨度与摘要追溯到特定来源
  版本的确定性块。重复摄取相同内容会去重为同一版本；删除会移除版本与块
  （外部向量删除仍由调用方负责）。

- 组合：`Runnable` 管道（`Pipe`/`Parallel`）与 `RAGChain`（检索 → 带标签上下文的提示词 → 模型 → 解析），提供结构化引用、无证据时弃权、有界会话记忆以及文本/JSON 输出解析器。检索文本以带标签的不可信数据组装，绝不当作指令。

- 质量与 grounding 辅助：用于检索夹具的 `RecallAtK`/`PrecisionAtK`/`ReciprocalRank`/`DedupHits`、基于证据存在的 `CheckGrounding`（supported/unsupported/abstained，非逐主张蕴含判定），以及必须在答案返回或记入记忆前通过的应用验证 `RAGChain.ValidateAnswer`。

- 可运行的文档接地示例：`go run ./cmd/examples rag` 摄取有界文档、索引其块，并通过 `RAGChain` 以结构化引用与 grounding 状态作答——完全本地，示例的词法嵌入器通过与生产模型嵌入器相同的 `Embedder` 适配点提供。`ChainEvent.SafeDescription` 是可安全记录日志的 chain 事件形式（仅步骤/命中数/错误存在性）。引擎侧 `workflow` 事件/检查结果同样不含载荷。
- 多租户责任：租户 ID 与元数据过滤由应用提供（`Retriever` 过滤器 / `DocumentStore` 租户检查）；库对所给予的数据强制执行范围，但不认证用户也不提供凭据。

## 限制

- 仅发布纯文本和 Markdown 摄取；其他格式需要先有各自的解析器与安全限制。
  `DocumentStore` 是内存参考存储——持久化由应用适配器负责。
- 尚无已发布的受支持 TASK_14 编码器架构绑定。本地模型嵌入器与远程提供商通过
  `FuncEmbedder` 或应用实现的自定义 `Embedder` 接入。
- 尚无近似索引或外部向量数据库发布；未来的适配器将在能力检查之后实现相同的
  `VectorStore` 契约。
- 检索质量完全取决于所提供的嵌入器。

## 参见

- [`workflow` 包](workflow.md)
- [`inference` 包](inference.md)
- [`data` 包](data.md)
