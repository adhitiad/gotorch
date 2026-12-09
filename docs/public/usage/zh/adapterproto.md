# adapterproto 包

> 状态：`Experimental` · Import: `github.com/adhitiad/gotorch/src/adapterproto` · 语言：中文

## 概述

面向可选外部计算 worker 的版本化（协议版本 1）、带身份验证、有上限的线协议：交换 `polyglot`
广告的握手、协商后的操作调用、分块并经摘要验证的张量载荷、取消与优雅关停。

## 用法

```bash
go doc github.com/adhitiad/gotorch/src/adapterproto
go test ./src/adapterproto -count=1
```

## 契约

- 握手失效关闭：第一帧必须是带有受支持协议版本与服务器 `Authenticator` 可接受凭据的 hello。
  Authenticator 为 nil 时所有握手都会被拒绝。回调函数返回已验证的 worker 身份；应用将其绑定到
  现有的 gateway/fleet 凭据检查。
- 验证后，服务器发送其 `polyglot.Advertisement`；客户端用 `polyglot.Negotiate` 将其与自身
  的 `HostRequirements` 比对。不兼容的协商会使连接失败。
- 操作是由应用注册的 Go 处理函数，必须与广告完全一致。协议从不执行网络命令，也从不加载代码。
- 载荷采用长度分帧，超过 `MaxChunkBytes` 时分块，按重组载荷的摘要验证，并由 `Limits` 在两侧
  限制大小。版本 1 仅支持连续行主序张量。
- 截止时间随调用头传输并约束处理函数上下文；取消帧取消对应的执行中处理函数。已完成的结果
  按（操作、请求 ID）以有界的条目数与字节数缓存；重放已完成的请求 ID 返回缓存结果，不再
  重新执行处理函数。
- 客户端重试有上限（`RetryPolicy`），仅适用于传输故障，且始终复用同一请求 ID。结构化错误
  使用闭集代码；处理函数的错误文本从不转发。
- 关停是显式帧交换：执行中的处理函数被取消，并在宽限期内等待其停止，然后关闭连接。
- 租户与关联 ID 从调用方的可观测性上下文传播，仅用于归因，永不授予授权。幂等缓存按已验证
  身份加租户限定作用域。张量载荷在链路上是小端连续副本，不假设零拷贝或共享内存。

## 验证

```bash
go test ./src/adapterproto -count=1
```

## 参阅

- [多语言互操作指南](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`polyglot` 包](polyglot.md) · [`gateway` 包](gateway.md)
