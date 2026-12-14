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
- 只有一个静态 Bearer 令牌——没有按客户端的身份或细粒度授权。共享部署请在受信任的反向代理处配置 TLS 终止和按客户端认证；不信任转发的头部。
- `list_packages` 中的 `SourceExists` 反映完整仓库检出布局；在仅文档部署中，即使文档可提供，该值也可能为 false。

## 参见

- [根包](root.md)
- [`workflow` 包](workflow.md)
- [使用指南索引](README.md)
