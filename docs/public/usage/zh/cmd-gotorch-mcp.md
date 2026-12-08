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

设置令牌后，远程客户端会发送 `Authorization: Bearer <token>`。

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

- HTTP 传输故意保持最小化：每个 POST 一个 JSON 请求/响应，没有服务器主动发起的
  SSE 流或会话恢复。
- 只有一个静态 Bearer 令牌——没有按客户端的身份。共享部署请在反向代理处
  配置 TLS 与按客户端认证。
- `list_packages` 中的 `SourceExists` 反映完整仓库检出布局；在仅文档部署中，
  即使文档可提供，该值也可能为 false。

## 参见

- [根包](root.md)
- [`workflow` 包](workflow.md)
- [使用指南索引](README.md)
