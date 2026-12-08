# `workflow` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/workflow`

## 概述

`workflow` 提供不可变的类型化工作流定义、确定性 DAG 校验与排序，以及带单次运行预算、
分支、有界重复、追踪事件和取消机制的本地进程内执行引擎。模型、检索和工具的执行由
应用提供的处理函数完成；引擎本身不包含模型解析器或计算内核。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/workflow"
)

func main() {
	def := &workflow.Definition{
		Name:    "greet",
		Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "up", Kind: workflow.NodeTransform, Version: "1", OutputType: "string",
				Handler: workflow.TransformFunc(func(in workflow.NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1",
				DependsOn: []string{"up"}, InputType: "string", Handler: workflow.ResponseHandler,
			},
		},
	}
	run, err := workflow.NewEngine().Run(context.Background(), def, "hello", workflow.RunOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Println(run.Result) // hello!
}
```

## 契约

- `Definition.Validate` 会拒绝重复的节点 ID、未知的 kind 或依赖、缺少处理函数的节点、
  生产者 `OutputType` 与消费者 `InputType` 不匹配、无效的 `When` 门控、小于 1 的重复次数，
  以及依赖环。
- `TopologicalOrder` 是确定性的：在就绪节点中，字典序最小的 ID 最先运行。
- 带 `When` 的节点仅当条件节点（必须列入 `DependsOn`）产生期望的 bool 时才运行；
  否则该节点被跳过，下游输入中对应依赖为 `nil`。
- `Repeat.Count` 限制每个节点的迭代次数；每次迭代计作一步，模型调用在处理函数运行前
  原子地预约。
- 预算（`MaxSteps`、`MaxModelCalls`、`MaxTokens`、`MaxElapsed`、`MaxConcurrent`、
  `MaxOutputBytes`）超限时，运行以包装 `errs.ErrResourceExhausted` 的错误停止。
  模型节点可以返回 `ModelResult` 报告 token 用量。
- 处理函数失败以包装原因的 `*RunError`（节点 ID + 步数）返回；上下文取消会产生
  已取消的运行状态。
- `Start`/`Resume` 在节点边界对运行状态进行检查点：已完成的节点不会重复执行，
  计数器为累计值，检查点信封带模式版本并通过摘要校验，租户不匹配会被拒绝。
  内存 `CheckpointStore` 按租户+运行保存最新检查点（历史记录数可配置），
  已完成的运行会删除其检查点。被检查点的运行中节点输出必须是可 JSON 序列化的。

- 工具存放在 `ToolRegistry` 中，具有类型化契约（名称/版本、输入/输出类型、
  必需能力与机密作用域、超时、并发数、结果上限、幂等类别）。每次运行的
  `ToolPolicy` 将工具列入允许列表，并授予能力/作用域/租户；未注册或未授权的调用
  会在处理函数运行前被拒绝。重试仅允许用于 `retry_safe`/`keyed` 工具，并强制执行
  每个工具的速率限制与输出校验。处理函数在进程内运行——注册表是策略门禁，
  不是沙箱。`HTTPToolHandler` 只与允许列表中的主机进行 https 通信，且响应大小受限。

- 流式与检查：`Engine.Stream` 在后台运行工作流，并通过有界通道转发每个 trace 事件（`RunStream`，可通过 `RunStream.Cancel` 取消）；`Definition.Inspect` 与 `Run.Inspect` 返回不含载荷的结构摘要。事件按类别划分（按类型区分的 `node` start/finish/skipped/error——model、retrieval、tool、transform——外加 `budget` 拒绝事件与 `terminal` 事件；暂停的片段以 `paused` 事件结束），`TraceEvent.SafeLogLine` 仅输出结构字段：提示词、文档、工具参数、模型输出与密钥默认不会出现在事件、检查结果或安全日志行中。可运行示例：`go run ./cmd/examples workflow`。
- 仅本地与多租户责任：引擎为进程内运行，无网络与托管服务；处理函数、检查点存储与嵌入器均为应用适配器。租户身份由调用方提供（`RunOptions.TenantID` / `ToolPolicy.TenantID`）并由引擎/注册表强制执行，但身份验证、密钥配置与持久化选择仍属应用责任。

## 限制

- 本包是带检查点/恢复以及工具注册表/策略的图/引擎核心（TASK_16 T16.1–T16.3）。
  RAG 摄取/检索绑定（T16.4–T16.6）尚不属于本包。
- 循环是按节点的有界展开重复，不是图中的回边；循环依赖始终被拒绝。
- 运行预算统计工作流层面的资源（步数、token、估计输出字节）；它不是模型/会话执行内部
  `memory.Budget` 字节记账的替代品。
- `MaxConcurrent` 大于 1 时，节点按层并行执行。追踪序号对每个事件都是确定性的，
  但 `OnEvent` 回调的调用顺序可能与序号顺序不同。

## 参见

- [`inference` 包](inference.md)
- [`memory` 包](memory.md)
- [`storage` 包](storage.md)
- [内存模型](../../guides/MEMORY_MODEL.md)
