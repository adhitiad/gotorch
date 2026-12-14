# `observability` 包

> 状态：`Implemented（已实现）` · 导入：`github.com/adhitiad/gotorch/src/observability`

## 概述

为运行时 telemetry 提供稳定的关联标识符、无载荷的生命周期事件、稳定的
错误类别以及 W3C trace context 传播。本包仅定义和验证契约：不打开网络
连接、不读取环境变量，也不安装全局 sink。

## 用法

```bash
go doc github.com/adhitiad/gotorch/src/observability
go test ./src/observability -count=1
```

## 契约

`Correlation` 携带可选的有界标识符——关联、请求、会话、租户、模型与
模型修订、工作流运行、分布式运行和 worker——其上限与可信来源见
[Operability](../../guides/OPERABILITY.md)。字段为空表示该维度不适用；
完全为空的关联也是有效的本地运行方式。

`Event` 没有自由文本字段，因此无法携带 prompt、文档、tool 载荷、
secret 或原始错误文本。stage 是封闭集合（`model.resolve`、
`model.load`、`tokenize`、`prefill`、`decode`、`retrieval`、
`tool.execute`、`gateway.route`、`worker.rpc`、`workflow.node`），
生命周期值包括 `start`、`finish`、`error`、`cancelled`、`paused`、
`skipped`。

`Classify` 通过对核心 sentinel 使用 `errors.Is` 将错误映射到稳定类别；
未分类错误归为 `internal`，且从不解析错误文本。各包专属 sentinel 由
其所属包映射到同一封闭类别集合。

传播仅使用 `X-Correlation-Id`、`X-Request-Id` 和 W3C `traceparent`
（版本 00）。租户与 worker 身份从不接受自客户端标头。`tracestate`
不予转发。

`Registry` 是可选的进程内收集器，收集带类型的 counter、gauge 与
histogram。`RegisterDefaults` 注册 load、queue、prefill/decode、cache、
memory、retrieval、tool、gateway、worker RPC 与 workflow 的标准目录。
series 数量默认受限（1024），label 值必须属于已注册的封闭集合，
export 是可选的：nil exporter 或 nil registry 均为 no-op，
`PrometheusExporter` 仅写入应用自有的 `io.Writer`。

`Tracer` 将不含载荷的 span 记录到调用方安装的 `SpanRecorder`
（本地有界检查使用 `MemoryRecorder`）。span 已配线于 gateway 的解析与
路由、worker RPC 客户端与服务端、模型加载、分词、prefill/decode
forward 调用、retrieval 与 tool 执行；nil tracer 不启动 span。记录包含
每步耗时、结果、稳定错误类别与上下文截止时间——从不包含内容。

`Logger` 将事件与 span 转换为已脱敏的结构化记录，交给 `LogSink`
（`JSONSink`、`SlogSink` 或有界 `AsyncSink`）。错误文本仅分类，永不
记录；敏感字段变为 `[REDACTED]`；sink 故障与 panic 只计数，永不传播
给调用方。

`CollectHealth` 构建有界快照，将 liveness、readiness、degraded 与
draining 置于独立轴上，并包含 goroutine、文件描述符、mapping、cache、
queue、session 与 worker 计数。`CaptureProfile` 在显式上限内按需写入
CPU、heap 或 goroutine profile。

`CollectMemoryProfile` 将 heap、resident set、mapped virtual bytes、
virtual size、KV cache 与 workspace 按每个组件 measured/estimated/
unavailable 的来源加以关联。`MemorySampler` 按调用方选定的间隔保留
有界样本，`SummarizeSpans` 从 span 时间戳导出加载时间、TTFT 与 token 间
延迟。

`EvaluateSLOs` 与 `AlertEvaluator` 将快照转换为 SLO 状态以及
pending/firing/resolved 告警信号，阈值由部署方持有。`WebhookExporter`
在 Prometheus 文本 exporter 之外增加可选的 JSON 推送路径；两者均非必需。

`cmd/gotorch-mcp` 中的只读 MCP 接口（TASK_47）将这些契约投影给经授权的调用方：来自 `CollectHealth` 的健康快照、该进程实际记录的指标的限定汇总、调用方作用域的运行与审计事件元数据，以及仅对操作员声明的 SLO 求值。它不增加导出器或第二个遥测存储；确切的工具、角色、窗口、保留与隐私边界见 [`cmd/gotorch-mcp` 使用页面](cmd-gotorch-mcp.md)。

## 验证

```bash
go test ./src/observability -count=1
```

## 另见

- `inspect`、`gateway`、`distributed`、`workflow`
- [Operability](../../guides/OPERABILITY.md)
- [公开文档索引](../../README.md)
