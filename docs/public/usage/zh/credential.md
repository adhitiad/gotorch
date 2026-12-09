# `credential` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/credential`

## 概述

credential 包为客户端 API key、服务/worker token 与工具密钥提供作用域受限的凭据与凭据提供者。静态内存提供者可签发、认证、轮换与吊销凭据；外部密钥管理器通过 `Provider` 接口接入。

## 用法

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
)

func main() {
	ctx := context.Background()
	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		panic(err)
	}
	issued, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID:  "tenant-a",
		SubjectID: "worker-svc",
		Kind:      credential.KindService,
		WorkerID:  "worker-1",
		Actions:   []authz.Action{authz.ActionToolInvoke},
		TTL:       time.Hour,
	})
	if err != nil {
		panic(err)
	}
	auth, err := provider.Authenticate(ctx, issued.Secret())
	if err != nil {
		panic(err)
	}
	fmt.Println(auth.Principal.ID) // worker-svc
}
```

## 契约

- 存储的只有 secret 的 SHA-256 哈希。比较对全部已注册凭据（含轮换窗口内的旧 secret）以常量时间进行。
- 已吊销、已过期与尚未生效的凭据以不同 sentinel 被拒绝，且同时包裹 `errs.ErrUnauthenticated`；错误消息从不包含所提交的 secret。
- 轮换会签发新 secret，旧 secret 在配置的重叠窗口内仍有效（此类认证标记为 `ViaPreviousSecret`）。已吊销或已过期的凭据不可轮换。
- 作用域遵守最小权限：service 凭据携带显式的 authz action，tool 凭据绑定到单个工具名与显式密钥范围，空 action 列表不通过本包授予任何 action。
- 签发的 secret 在 `String`、`GoString` 与 JSON 编码中被脱敏。凭据元数据从不包含 secret 或哈希，可安全记录与序列化。
- 外部密钥管理器是 `Provider` 接口之后的可选适配器。本包不要求任何厂商 SDK 或网络调用。

## 限制

- 实验性质：静态提供者为每进程内存状态，自身没有持久化。
- gateway 的 client key 与 worker token 存储尚未采用本包；在接入前保持现有的轮换与过期行为。

## 参见

- [`identity` 包](identity.md) · [`authz` 包](authz.md) · [`hub` 包](hub.md)
