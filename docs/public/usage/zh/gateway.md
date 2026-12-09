# `gateway` 包

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/gateway`

## 概述

`gateway` 为在同一进程注册的模型提供版本化 HTTP 推理 API 子集（仅本地拓扑，TASK_17 的 T17.1）：`GET /healthz`、`/readyz`、`/diagnostics`、`/v1/models`、`POST /v1/chat/completions`（含 SSE 流式）与 `POST /v1/embeddings`，仅使用 Go 标准库 HTTP 服务器。端点名称遵循 OpenAI 子集形状；这并不主张完整的 OpenAI API 兼容性。工作进程注册、路由、带作用域与租户配额的客户端/工作进程鉴权、TLS/mTLS 辅助与审计事件见下文；多主机运行仍属可选证据（见运行手册），不是已发布的主张。

## 用法

```go
backend := gateway.FuncChatBackend{
	GenerateFn: func(_ context.Context, _ string, _ int) (string, gateway.Usage, error) {
		return "hello from gateway", gateway.Usage{PromptTokens: 2, CompletionTokens: 3}, nil
	},
}
srv, err := gateway.NewServer([]gateway.Model{{ID: "demo", Chat: backend}}, gateway.Config{})
ts := httptest.NewServer(srv.Handler())
```

真实本地模型可运行 `go run ./cmd/gateway -path=model.gguf`（见 `cmd-gateway` 页面），或通过随附的后端适配器接入 `inference.TextGenerator` / `inference.GGUFGenerator` / `rag.Embedder`。

## 契约

- Chat 与 embeddings 是模型元数据中不同的能力；请求模型不支持的操作会在调用后端前失败。
- 提示组装是确定性的：以 `role: content` 行以换行连接，除非最后一条消息来自 assistant，否则以 `assistant:` 结尾。子集仅包含 system/user/assistant 纯文本消息；tool/function 内容被拒绝。
- 采样参数（`temperature`、`top_p`、惩罚项、`seed`、`stop`、`user`）会校验类型后被忽略：采样是后端构造时的配置。`n` 非 1 与未知 JSON 字段被拒绝。
- 限制显式且有界：请求 body 字节、消息数量、组装后提示字节、`max_tokens` 上限与默认值、embedding 输入数量/字节、生成响应字节，以及可选的每请求时长。后端 token 限制仍在后端内部执行。
- 每个响应都带 `X-Request-Id`（客户端提供且有效时用客户端值，否则由服务器生成）。错误使用单一结构化 JSON 形状与静态通用消息：提示、后端错误文本与密钥永不回显。
- 流式使用 Server-Sent Events：每个后端增量一个块，最后是带 `finish_reason` 的块，再加 `data: [DONE]`。流开始后的后端失败以不含 `[DONE]` 的 `error` 事件发送；客户端断开会取消后端上下文。一个 HTTP 请求恰好一次生成：无自动重试。
- 若设置 `Config.AuthToken`，除 `/healthz` 外所有端点都要求 `Authorization: Bearer <token>`（常量时间比较）。这是过渡期的单令牌门，不是后续工作的范围鉴权。
- GGUF 适配器注意：每请求 `max_tokens` 无法转发给生成上限在构造时固定的 `inference.GGUFGenerator`；生成器上限生效且永不被突破。

- 工作进程目录（`Directory`）：工作进程注册版本化的 `CapabilityDescriptor`（模型修订、架构、分词器、量化、算子、上下文上限、平台、内存字节、最大并发、任务）。注册要求工作进程鉴权成功（若配置了鉴权器）以及强制性的应用 `Verifier` 批准；被拒绝的描述符永不存储。心跳租约（默认 15 秒）使注册保持新鲜；过期租约被拒绝并清理。模型就绪是与进程存活分离的门：注册以 `loading` 开始，只有 `MarkReady`（它会重新运行 verifier）才会使工作进程合格。`Directory.Eligible` 仅返回 ready、租约新鲜且匹配查询（模型、任务、上下文、内存、平台、必需算子）的描述符，顺序确定；到工作进程的请求路由是后续子任务。

- 路由与调度（`Router`，可经 `Config.Router` 或 `Server.SetRouter` 启用）：策略有 `local_first`（默认）、`local_only`、`workers_only` 与 `least_loaded`。分发通过工作进程目录与本地后端匹配模型/任务，尊重量化、平台、上下文、必需算子与内存适配，然后选择负载最低的候选。等待槽位的作业位于有界公平队列中（按 key 轮询、总量与每 key 上限；溢出被立即拒绝并表现为 429），且在排队期间尊重上下文期限。预留按工作进程计算并发槽位与估算字节。重试/故障转移：embeddings 可重试；chat 生成仅在有 `Idempotency-Key` 时重试，且在首个流增量之后永不重试。重复的非流式 key 会加入同一在途执行或返回其缓存结果（保留有界）；流式 key 单次使用，重复使用被拒绝（409）。`Router.Stop` 取消排队作业，并以其上下文限制在途完成。`EmbedBatcher` 按后端合并并发的单输入 embeddings（按大小或窗口刷新）。不主张生成批处理与 prefill/decode 调度：后端契约尚未暴露这种分离。

- 流式中继与会话亲和：工作进程增量经有界管道（可配置条目与字节，默认 16 与 256 KiB）到达 SSE 写入器，慢客户端以背压阻塞生产者而非无限缓冲。客户端断开、期限到达或写入器出错会取消管道与执行器上下文并释放工作进程槽位与预留。`X-Session-Id`（HTTP）/ `RouteRequest.SessionID` 在工作进程仍合格期间给予到上次成功工作进程的路由亲和；执行器接收会话 ID 用于其侧的会话/KV 状态（无状态本地后端会忽略）。工作进程丢失时 KV 状态永不迁移：会话重新路由并从请求记录开始。首个增量之后重启流仅在明确许可时进行（`X-Gateway-Allow-Restart: true` / `AllowStreamRestart`）。

## 安全性

- 客户端鉴权基于作用域：`StaticClientAuthenticator` 验证哈希 API 密钥（常量时间），支持密钥轮换重叠窗口与过期，并将每把密钥绑定到租户与作用域（`models:read`、`chat:create`、`embeddings:create`、`diagnostics:read`）。端点强制执行各自作用域；缺少作用域为 403。旧版单一 `AuthToken` 保留为本地开发快捷方式（全部作用域）。`/healthz` 始终免鉴权。
- 工作进程鉴权：配置鉴权器后，目录对注册、心跳、就绪、排空与注销每项操作都鉴权，且鉴权身份必须与描述符工作进程 ID 一致。能力验证仍强制且与鉴权分离。
- 租户隔离：每租户配额（令牌桶速率加最大并发）返回带 `Retry-After` 的 429；`TenantModels` 限制租户可列出或调用的模型。已鉴权租户身份同时成为路由器队列 key，一个租户无法使其他租户公平队列饿死。
- 审计事件（`AuditSink`）仅携带时间、请求 ID、租户/密钥或工作进程 ID、操作、模型与结果。事件类型无载荷字段，故提示、文档、token、输出与密钥无法经此记录。
- TLS：`ServerTLSConfig`/`ClientTLSConfig` 构建 TLS 1.2+ 配置；提供客户端 CA 时要求已验证的客户端证书（mTLS）。`cmd/gateway` 拒绝非回环地址上的明文 HTTP，除非显式传入 `-allow-plaintext`。
- 威胁模型摘要：客户端不可信——所有请求体有界且 schema 校验，错误消息静态。工作进程在鉴权前不可信。提示注入是模型层关注；网关从不记录提示内容。网关自身不发起出站连接；应用执行器外呼时必须对目的地做白名单。

## 运维手册

- 启动：构建一个 `Server`（可选 `Router`）；对外服务前先检查 `/readyz` 与 `/diagnostics`。
- 指标：`/diagnostics` 暴露请求计数、限制、工作进程状态/租约过期；有路由器时还暴露每工作进程聚合：活跃/峰值并发、预留对声明内存字节、完成/失败、token 与每秒 token、平均执行、首 token（TTFT）、队列等待时长，以及本地/工作进程/亲和选路计数。
- 优雅停机：在负载均衡停流后调用 `Server.Shutdown`（HTTP 排空后 `Router.Stop`）。工作进程经 `BeginDrain` 排空：不再分发新请求，在途作业完成。
- 工作进程丢失：由租约过期检测（默认 15 秒）。丢失工作进程上的在途作业以上游错误失败，并仅按重试规则故障转移。替代工作进程重新注册、重新验证、标记就绪后自动恢复合格。
- 多主机（可选，不凭回环测试主张）：在工作进程主机运行 `go run ./cmd/gateway -worker -path=model.gguf`（带 TLS/mTLS 标志），将网关 `HTTPWorkerExecutor` 指向它，并设置 `GOTORCH_GATEWAY_WORKER_URL` 运行 `TestMultihostWorkerOptIn`。`.github/scripts/gateway-multihost-verify.ps1`/`.sh` 包装器运行的正是该 harness。回环多进程证据存在（包括跨进程 mTLS），且现已有 Windows 主机 worker 进程与 WSL2 客户机内路由器之间的跨 OS 证据（chat、stream 与 embeddings 通过；终止主机 worker 会使客户机 harness 以连接被拒失败，重启 worker 后恢复）。WSL2 客户机是同一物理机器上独立的 OS/内核环境，经镜像回环网络通信，因此强于单 OS 回环，但仍不是独立物理机器的证据，该项尚未验证，不得由此主张。

## 限制

- 路由器经应用的 `WorkerExecutor` 适配器向已注册工作进程分发请求；本包不含工作进程线缆协议或多进程传输（由后续子任务负责），且经静态模型的本地快速路径在无任何工作进程时仍可使用。
- `ListenAndServe` 不配置 TLS 终止；请在嵌入应用中终止 TLS，或保持默认的回环绑定。
- 使用量 token 数恰为后端报告值；不报告 prompt token 的后端产生 0（表示未报告）。
- 租户隔离、每客户端配额与 TLS/mTLS 工作进程鉴权是后续网关子任务；可选的单一 bearer 令牌不能替代。

## 参见

- [`inference` 包](inference.md)
- [`rag` 包](rag.md)
- [`cmd-gateway` 可执行文件](cmd-gateway.md)
