# `cmd/gateway` 可执行文件

> Status: `Implemented` · Path: `cmd/gateway/main.go`

## 概述

为一个本地 GGUF 模型提供版本化 HTTP 推理 API 子集（TASK_17 的 T17.1）：通过与 `cmd/gguf` 相同的 `inference` 加载器加载模型，用 `gateway.GGUFBackend` 包装，并提供 `/v1/chat/completions`（含 SSE 流式）、`/v1/models`、健康、就绪与有界诊断。全部为纯 GoTorch；无 Python、无托管服务，HTTP 监听器本身之外无网络依赖。远程工作进程路由与 TLS 终止不在本可执行文件范围内。

## 用法

```bash
go run ./cmd/gateway -path=model.gguf -addr=127.0.0.1:8080
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-addr` | `127.0.0.1:8080` | 监听地址（默认回环） |
| `-path` | 必填 | GGUF 模型文件 |
| `-model` | 文件基名 | 注册的模型 ID |
| `-max-new` | `128` | 构造时固定的生成器新 token 上限 |
| `-max-prompt-tokens` | `512` | 生成器 prompt token 上限 |
| `-auth-token-env` | `GOTORCH_GATEWAY_TOKEN` | 持有可选 bearer 令牌的环境变量 |
| `-worker` | false | 提供工作进程 HTTP 协议（`/worker/chat`、流式、embed）而非推理 API |
| `-tls-cert` / `-tls-key` | 空 | TLS 服务器证书/密钥文件（两者必须同时设置） |
| `-client-ca` | 空 | 要求已验证客户端证书的 CA 文件（mTLS） |
| `-allow-plaintext` | false | 显式允许非回环地址上的明文 HTTP |

## 契约

- 标志错误以代码 `2` 退出；模型加载与服务失败以 `1` 退出；优雅关停（SIGINT/SIGTERM）以 `0` 退出。
- 模型必须在 GGUF 元数据中绑定分词器；该服务路径无演示分词器回退。
- Bearer 令牌从环境变量读取，永不经 argv，且永不打印。无令牌时，`/healthz` 之外的端点对同一机器上的本地进程开放（默认回环绑定）。
- 提示与输出内容不记录；启动行仅打印地址、模型 ID 与鉴权状态。

## 限制

- 仅一个嵌入式 GGUF 模型；在此之前 embeddings 端点报告该模型不支持，直到嵌入应用经 `gateway` 包注册 embedding 后端。
- 每请求 `max_tokens` 受网关上限约束，而有效生成上限由构造时的 `-max-new` 固定。
- 本可执行文件无 TLS 监听器、工作进程注册或多模型路由（后续 TASK_17 子任务负责）。

## 参见

- [`gateway` 包](gateway.md)
- [`inference` 包](inference.md)
- [`cmd-gguf` 可执行文件](cmd-gguf.md)
