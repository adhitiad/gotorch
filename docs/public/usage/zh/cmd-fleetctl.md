# `cmd/fleetctl` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/fleetctl/main.go`

## 概述

面向 fleet control plane 的 operator CLI。它只与经认证的 fleet HTTP API（`/fleet/v1`）通信，提供 typed 操作——inspect、configure desired state、enroll、deploy、rollback、drain、release、retire 与 requalify——不提供任何对 worker 主机的 remote shell 访问。无需 hosted platform：服务端就是在本地提供 model 的同一批 Go 进程。

## 用法

```bash
export GOTORCH_FLEET_TOKEN='<operator-scoped-credential>'
go run ./cmd/fleetctl -server https://controller.example:8443 health
go run ./cmd/fleetctl -server https://controller.example:8443 workers cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-get cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-put cluster-a desired.json
go run ./cmd/fleetctl -server https://controller.example:8443 enroll enroll.json
go run ./cmd/fleetctl -server https://controller.example:8443 deploy cluster-a inference deploy.json
go run ./cmd/fleetctl -server https://controller.example:8443 drain cluster-a inference worker-1 2 0
go run ./cmd/fleetctl -server https://controller.example:8443 drain-progress cluster-a inference worker-1 0 0
go run ./cmd/fleetctl -server https://controller.example:8443 retire cluster-a inference worker-1
```

| Flag | 默认值 | 用途 |
| --- | --- | --- |
| `-server` | 必填 | Control-plane 基础 URL（`http://` loopback 或 `https://`） |
| `-token-env` | `GOTORCH_FLEET_TOKEN` | 存放 bearer token 的环境变量 |
| `-timeout` | `30s` | 每次运行的请求超时 |
| `-allow-plaintext` | `false` | 显式允许向非 loopback 服务器使用明文 HTTP |

## 契约

- Bearer token 从 `-token-env` 指定的环境变量读取，绝不从 argv 读取。每个命令都要求该 credential 上带有匹配的 scoped operator action；缺失或已被轮换的 token 会在任何改变状态的调用被信任之前失败。
- 向非 loopback 服务器的明文 HTTP 默认拒绝，除非显式传入 `-allow-plaintext`。enroll 响应包含一次性的 worker secret；请按此对待 `enroll` 命令的 stdout，并限制包含 bootstrap secret 的 enroll 请求文件的权限。
- 输入文件（`desired.json`、`deploy.json`、`enroll.json`）由 CLI 限制大小，并由服务端在拒绝未知 JSON 字段的同时重新校验。文件路径是命令名之后的位置参数。
- 退出码：`0` 成功，`1` 服务端或传输失败（服务端错误体打印到 stderr），`2` 用法/配置错误。

## 限制

- CLI 是薄的 operator 客户端：它不启动 control-plane 服务器，不通过 `enroll` API 调用之外的方式自行注册 worker，不持续监视状态，也不在 worker 主机上执行任何命令。提供服务与 TLS 终止由挂载 fleet handler 的应用负责。

## 参见

- [`fleet` 包](fleet.md) · [`gateway` 可执行文件](cmd-gateway.md)
