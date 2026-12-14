# `cmd/gotorch-mcp` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/gotorch-mcp/main.go`

## 概述

这是一个只读 MCP（Model Context Protocol）服务器，它将本仓库的 GoTorch 文档
按包提供给任何支持 MCP 的智能体：包含导入路径与可用文档语言的包列表、
每个包/可执行文件的完整使用文档、在使用文档中的子字符串搜索，以及仓库的
`.agents/skills/` 下的智能体技能。

它支持两种传输方式，使同一文档既可离线/本地使用，也可在线/远程使用：

- **stdio（默认）** — 智能体在本地启动此进程；无需网络。
- **HTTP** — 面向远程智能体的 JSON-RPC 端点 `POST /mcp`（以及 `/healthz`），
  可选择静态 Bearer 令牌保护。面向互联网的使用请在反向代理处终止 TLS。

## 用法

本地（离线）智能体配置（通用 MCP 客户端形式）：

```json
{
  "mcpServers": {
    "gotorch-docs": {
      "command": "go",
      "args": ["run", "./cmd/gotorch-mcp"]
    }
  }
}
```

标志与环境变量：

```bash
go run ./cmd/gotorch-mcp                          # stdio，文档根目录 = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # 显式文档根目录
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # 在 /mcp + /healthz 上监听 HTTP
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -version
```

标志与环境变量：

```bash
go run ./cmd/gotorch-mcp                          # stdio，文档根目录 = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # 显式文档根目录
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # 在 /mcp + /healthz 上监听 HTTP
go run ./cmd/gotorch-mcp -http 8080               # 仅端口值也绑定 127.0.0.1
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 -allow-origin https://app.example.com
go run ./cmd/gotorch-mcp -version
```

仅端口值的 `-http` 绑定到环回地址。其他地址（`:8080`、`0.0.0.0:8080`、主机名或 LAN IP）被视为远程，需要非空的 `GOTORCH_MCP_TOKEN`/`-token`，并记录 TLS 警告。远程客户端在设置令牌时会发送 `Authorization: Bearer <token>`。

### HTTP 协议行为

端点使用无状态的每请求 `_meta` 的 MCP `2026-07-28` 和冻结的旧版 `2025-03-26` initialize 路径。没有会话、`Mcp-Session-Id`、独立的 GET 流或 SSE 响应。

- 现代请求必须发送 `MCP-Protocol-Version: 2026-07-28`、`Mcp-Method`，以及 `tools/call` 的 `Mcp-Name`；头部与正文比较，不匹配返回 `400` + `-32020`。`_meta` 缺失返回 `400` + `-32602`；不支持的版本返回 `400` + `-32022` 并列出受支持的版本。
- 旧版 `initialize` 客户端可省略头部；`MCP-Protocol-Version` 缺失仅在正文不携带现代 `_meta` 时被视为 pre-`2025-06-18` 流量。
- 需要 `Content-Type: application/json`，且 `Accept` 必须允许 JSON。仅 SSE 客户端会被 `406` 拒绝，因为服务器总是返回单一 JSON 对象。
- `Origin` 在身份验证前验证。存在的 `Origin` 值必须是环回或通过 `-allow-origin` 列出；`null`、`file://`、带路径和未知的源会收到 `403`。缺失的 `Origin` 对非浏览器客户端（如 CLI 智能体）被接受——浏览器总是会发送，因此这不是浏览器安全性的放宽。
- 通知以空正文的 `202` 接受。GET/DELETE/PUT/PATCH 返回带 `Allow: POST` 的 `405`。超过 1 MiB 的正文返回 `413`，超过 16 MiB 的响应被拒绝，请求超时 30 秒，超额并发返回带 `Retry-After` 的 `503`。

## 资源

服务器从 `docs/public/usage/{en,id,jp,zh}` 实时发现，为经过批准的使用文档提供只读 MCP 资源：

| 资源 URI 模式 | 用途 |
| --- | --- |
| `gotorch-docs://docs/public/usage/{lang}/{name}.md` | 单个使用文档页的完整 Markdown（`text/markdown`） |

- `resources/list` 返回所有可用资源，包含 URI、名称、MIME 类型和大小。
- `resources/read` 按 URI 返回单个资源的文本内容。
- URI 解析限制在经过批准的公共文档根目录；拒绝路径遍历、符号链接逃逸和不支持的方案（`file://`、`http://` 等）。
- 每个资源文件限制为 1 MiB 并验证为 UTF-8。

## 工具

| 工具 | 用途 |
| --- | --- |
| `list_packages` | 所有已文档化的包/可执行文件：名称、导入路径、语言、文档路径、状态、源码是否存在 |
| `get_package_docs` | 单页完整 Markdown（`name`，可选 `language`：en/id/jp/zh） |
| `search_docs` | 不区分大小写的子字符串搜索（`query`，可选 `language`/`limit`），含行号与片段 |
| `list_skills` | 仓库技能（名称、描述、路径） |
| `get_skill` | 按技能目录名获取完整 `SKILL.md` 内容 |

## 契约

- 实时跟随：包、可执行文件与技能的发现会在每次工具调用时重新读取文档树与
  源码布局（无缓存），因此框架更新——包/页面/技能的新增、删除或变更——无需
  重启服务器即可立即反映。尚无使用页面的源码目录仍会列出（languages 为空），
  标志为尚未文档化。
- 只读：服务器从不写文件、执行代码或发起出站网络请求。它打开的唯一套接字是
  `-http` 模式下的 HTTP 监听端口。
- 文档根目录必须包含 `docs/public/usage/en/`；否则启动会立即以明确错误失败。
  缺少 `.agents/skills/` 时仅返回空技能列表。
- 包名会针对路径遍历进行校验；未知的包/语言/技能会以工具错误
  （`isError: true`）返回。
- 通知不返回响应；未知方法/工具遵循 MCP 惯例。

## 限制

- HTTP 传输故意保持最小化：每个 POST 一个 JSON 请求/响应，没有服务器主动发起的 SSE 流、会话或会话恢复。
- 文档面使用单个静态 Bearer 令牌。运行时工具（见下）另外要求带角色的已验证按调用方主体；仅有传输令牌不能授予运行时访问权限。共享部署请在受信任的反向代理处终止 TLS；转发头仅在为运行时身份显式配置时才受信任（见运行时工具）。
- `list_packages` 中的 `SourceExists` 反映完整仓库检出布局；在仅文档部署中，即使文档可提供，该值也可能为 false。

## 运行时工具（可选，默认禁用）

同一可执行文件可选择提供一个小型、受限的运行时接口。**默认禁用**：不带 `-runtime-config` 时，服务器仅提供文档，与上文一致。不存在 shell、子进程、代码执行、文件写入、网络外连、模型下载、训练、检查点写入、部署或 worker 控制工具。

| 工具 | 用途 |
| --- | --- |
| `runtime_status` | 有界的 ready/degraded/unavailable 摘要与模型/后端计数（从不报告推理可用性） |
| `list_approved_models` | 操作员允许列表别名与不可变修订版，稳定排序，不含路径 |
| `inspect_approved_model` | 单个允许别名：架构、dtype、格式、量化、词表器、修订版、证据等级、回退原因 |
| `list_available_backends` | 已注册的制品适配器及其状态/证据；仅注册从不报告为可执行支持 |
| `run_bounded_inference` | 对单个已预加载的允许模型执行一次同步受限生成；仅在模型实际加载后才公布 |

没有异步结果工具：调用是同步且受限的；被拒或未知的别名返回单个通用拒绝，不泄露受保护别名是否存在。

### 启用与预置

```bash
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 \
  -runtime-config /path/to/runtime-tools.json \
  -runtime-registry /path/to/models.json
```

无效或不完整的配置会使启动以失败关闭方式终止。配置示例（时长接受 `"30s"` 等字符串；此文件不放任何秘密）：

```json
{
  "enabled": true,
  "model_aliases": [
    { "alias": "qwen-05b", "model_name": "qwen2.5-0.5b-instruct", "revision": "9217f5db79a29953eb74d5343926648285ec7e67" }
  ],
  "tool_policies": [
    { "name": "runtime_status", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_approved_models", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "inspect_approved_model", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_available_backends", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "run_bounded_inference", "enabled": true, "authorized_roles": ["operator"],
      "max_input_bytes": 65536, "max_output_tokens": 512, "max_context_tokens": 4096 },
    { "name": "get_runtime_health", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_runtime_metrics", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_inference_run_summary", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_runtime_events", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_slo_summary", "enabled": true, "authorized_roles": ["operator"] }
  ],
  "slo_definitions": [
    { "name": "tool_error_rate", "kind": "error_rate", "description": "Tool calls ending in error divided by completed outcomes.", "metric_name": "gotorch_tool_calls_total", "objective": 0.01, "window_seconds": 3600 }
  ],
  "caller_identity": {
    "require_authenticated": true,
    "principals": [
      { "id": "op-1", "roles": ["operator"], "token_env": "GOTORCH_MCP_OP_TOKEN" }
    ]
  },
  "timeouts": { "mcp_request_timeout": "30s", "inference_timeout": "30s" },
  "concurrency": { "max_in_flight": 4, "max_queue_depth": 8 },
  "quotas": { "max_calls_per_caller_per_minute": 60, "max_concurrent_calls_per_caller": 2, "max_total_concurrent_calls": 4 },
  "retention": { "ttl": "10m", "max_retained_results": 1000 }
}
```

模型选择始终使用这些映射到不可变注册表修订版的不透明别名——从不使用调用方提供的路径或 URL。模型注册表（`models.json`，schema version 2）记录操作员预置的名称、版本、相对目录、带 SHA-256 摘要的制品、修订版与描述元数据。启动时服务器仅加载注册表目录内受限的 GGUF 制品（严格权重；GGUF 元数据绑定的词表器为必需）。加载失败的模型报告为 degraded，从不公布为可执行；其他格式仅供检查。

### 预算、授权与审计

- 每次运行时调用都要求带角色的已验证已认证主体，且该角色须被该工具策略允许（默认拒绝）。主体 Bearer 令牌在启动时从已配置环境变量（`token_env`）读取一次，以常量时间比较，并为启动快照：轮换需要受控重启。已配置的 `trusted_header` 仅在受信任反向代理之后才受尊重。stdio 默认没有主体，除非操作员为其启动的子进程显式设置 `GOTORCH_MCP_STDIO_CALLER` 为已配置主体 ID。
- 推理前后服务器强制执行提示字节上限、`max_output_tokens`、模型上下文上限、推理/MCP 超时、并发与队列上限、由模型描述符导出的单次运行工作区预留，以及按调用方/总量准入配额。队列满或超预算的调用以通用方式失败（`model runtime busy`、`inference timed out`、`inference cancelled`），不含后端细节。
- 生成为确定性贪心解码；调用方不能选择采样参数、后端、加载器或代码。结果包含别名、修订版、实际绑定的后端能力、受限输出、`output_trust: untrusted_model_output`、token 数、时长和结束原因。模型输出是不可信数据：切勿执行它或将其视为服务器指令。
- 每次运行时调用产生一条脱敏审计记录（允许/拒绝、允许别名、主体 ID、原因类别、模型/修订版关联、时长、token 数），通过 TASK_21 日志契约以 JSON 行写入 stderr。提示、补全、令牌、头与文件路径从不审计。

### 通用客户端示例

客户端支持因 MCP 修订与传输而异；从 `tools/list` 开始。通用 HTTP 形状（令牌来自你的 shell 环境，绝不提交真实令牌）：

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json' \
  -H 'MCP-Protocol-Version: 2026-07-28' \
  -H 'Mcp-Method: tools/call' \
  -H 'Mcp-Name: runtime_status' \
  -H "Authorization: Bearer $GOTORCH_MCP_OP_TOKEN" \
  -d '{"jsonrpc":"2.0","id":"1","method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}},"name":"runtime_status","arguments":{}}}'
```

### 事件关停

`SIGINT`/`SIGTERM` 先排空在途传输请求，再关闭已加载模型。最快遏制办法是重启时去掉 `-runtime-config`（运行时工具消失），或在操作员配置中删除/撤销别名与主体后重启；配置与令牌均为启动快照，编辑不会实时生效。

### 限制

- 仅同步调用；没有后台任务、结果获取、流式 token、批量 API 或调用方可选的采样/后端。
- 仅操作员预置且启动严格加载成功的 GGUF 模型可运行推理；其余明确失败为 unavailable/degraded，不会静默回退。
- 单次运行工作区预留是运行时准入路径强制的描述符导出估值，不是精确内存测量。
- 该接口的真实检查点一致性为环境门控资格验证（`GOTORCH_MCP_TEST_GGUF`）；普通 CI 无固定夹具时会跳过，原生 Linux 执行证据来自推送时的 CI 矩阵。

### 可观测性工具（TASK_47）

相同的 `-runtime-config` 启用还暴露五个只读可观测性工具。它们是将现有 TASK_21 契约（`src/observability`）投影到本进程上的结果——没有新的遥测管道、导出器、仪表盘或监控数据库，也没有任何工具可以重置指标、更改 SLO 或策略、启用剖析，或以其他方式变更运行时。与检查工具一样，它们仅在现代 `tools/list` 路径上公布，绝不会在遗留路径上；每次调用都要求相同已验证主体，且其角色被该工具策略允许（默认拒绝；按需添加上例中的五个 `tool_policies` 条目）。

| 工具 | 用途 | 范围 |
| --- | --- | --- |
| `get_runtime_health` | 调用时采集的 TASK_21 健康快照：存活、就绪、派生状态/原因、goroutine、平台提供时的文件描述符、存储映射、实测推理队列深度 | 进程级聚合，角色门控 |
| `get_runtime_metrics` | 本进程记录的三个指标的限定汇总（见下）：类型、单位、聚合、可用性、系列 | 进程级聚合，角色门控 |
| `get_inference_run_summary` | 调用方自身此前一次受限运行的仅元数据摘要（`run_id` 来自其同步响应） | 调用方作用域 |
| `list_runtime_events` | 调用方自身最近的已脱敏运行时审计事件，最新优先，`limit`（默认 20，最大 50）与 `offset`（最大 256） | 调用方作用域 |
| `get_slo_summary` | 仅对 `slo_definitions` 中声明的 SLO（最多 16，启动时验证）按当前快照求值 | 进程级聚合，角色门控 |

健康投影刻意省略 worker、session 与 cache 维度：本进程不拥有其中任何一个，因此不会将它们报告为实测零。文件描述符计数带有明确的 `available` 标志（仅 Linux）。

指标是自进程启动以来的累计值（没有滑动窗口），不是速率。固定允许列表恰好如下：

| 指标 | 类型 / 单位 | 聚合 | 标签 |
| --- | --- | --- | --- |
| `gotorch_generation_tokens_total` | 计数器 / token | 累计总数 | 仅 `kind=decode`（prefill 从不估算） |
| `gotorch_tool_calls_total` | 计数器 / 次调用 | 累计总数 | `outcome=success\|error\|cancelled\|denied` |
| `gotorch_tool_duration_seconds` | 直方图 / 秒 | 累计分布（count、sum、原始桶计数） | 同上 `outcome=...` |

没有记录系列的指标报告 `available=false`，这与已记录的零不同。不会接受指标名、标签选择器、PromQL 或其他查询语法。调用自身在快照之后记录，因此指标响应从不包含其自身调用。其他 TASK_21 目录指标（网关、worker RPC、检索等）本进程并不记录，也不在此处公布。

运行摘要只包含调用时已产生的元数据：别名、模型名/修订版、实际绑定的后端、开始/结束时间、时长、可用时的 token 数、输出 token 上限、完成原因，以及失败时的稳定 TASK_21 错误类别。失败运行同样只记录元数据，但错误响应保持上文的通用文本，不带 `run_id`。保留遵循 `retention` 配置（`ttl` 清理与 `max_retained_results`，夹紧到 1–1024，最旧优先淘汰），且仅保存在内存中：重启会清空全部运行摘要与事件。未知、过期、格式错误和他人运行 ID 无法区分。

`list_runtime_events` 只返回调用方自身的审计记录，它们在存储前已由 TASK_21 日志记录器脱敏（同一记录仍以 JSON 行写入 stderr）。投影字段为时间、级别、消息、环节、流转状态、错误类别、时长，以及允许列表审计字段 `tool`、`decision`、`reason`、`alias`、`tokens_generated`。它不是通用日志浏览器：没有过滤器、全文搜索、trace 查询，也没有他人的事件。

`get_slo_summary` 只求值操作员声明的 SLO。TASK_21 的 `ReferenceSLOs()` 示例不会自动暴露；需要时请显式复制到 `slo_definitions`。每个结果报告状态（`met`、`breached` 或 `insufficient_data`）、数据充足时的实测值、目标、单位、配置的 `window_seconds` 意图，以及测量来源（`metrics`、`health` 或 `memory`）。求值器原样评判快照：自进程启动以来的累计指标加上时点健康/内存——配置窗口是部署意图，不是实测滚动窗口。数据缺失或不足时始终为 `insufficient_data`，绝不为 `met`。本进程无法测量的内存组件（KV 缓存、工作区）保持 unavailable，而非零。未声明任何 SLO 时，该工具以 `available=false` 和明确原因成功返回。

全部五个工具的隐私边界：不包含 prompt、completion、文档内容或工具载荷；不包含 token、凭据、标头或原始环境变量；不包含文件系统路径；不包含健康计数之外的宿主机细节；不跨调用方访问运行或事件。查询是短同步读取——但声明了 `memory_budget` SLO 时，SLO 摘要会为该次调用采集时点内存剖析（带其已文档化的 `ReadMemStats` 成本）；没有此类 SLO 时不采集内存。

## 参见

- [根包](root.md)
- [`workflow` 包](workflow.md)
- [使用指南索引](README.md)
