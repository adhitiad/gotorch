# `identity` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/identity`

## 概述

identity 包为多租户治理定义受信任的身份契约：`TenantID`、`Principal`、`ServiceIdentity`、`ResourceOwner` 和 `RequestContext`，以及通过 `context.Context` 的验证传播。本包自身不执行认证；所有值都必须由受信任的认证边界生成。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		Roles:      []identity.Role{identity.RoleReader},
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(ctx, p)
	if err != nil {
		panic(err)
	}
	got, err := identity.RequirePrincipal(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(got.ID, got.TenantID) // key-1 tenant-a
}
```

## 契约

- Principal 只能由受信任的边界创建：凭据认证器、已验证的对等方，或受信任的进程内应用代码。身份绝不能来自请求体、未认证的请求头、文档内容或模型输出。
- 除 `PrincipalLocal` 外，每种 principal 类型都必须填写 `TenantID`；本地 principal 的空 tenant 不匹配任何租户资源，除非 policy 显式允许跨租户访问。
- 标识符有长度限制（128 字节，worker/run ID 为 256 字节），必须是有效 UTF-8，且不能包含控制字符或首尾空格。
- `WithPrincipal` 与 `WithRequestContext` 在写入时验证并存储副本。无有效 principal 时，`RequirePrincipal` 返回 `errs.ErrUnauthenticated`。
- `ResourceOwner` 始终明确给出一个 tenant，并（在已知时）记录所有者 principal 或 service。

## 限制

- 实验性质：当上下文中存在已认证 principal 时，gateway、registry、RAG、workflow、inference scheduler、generation 与 gateway routing 边界会强制执行这些类型；不存在时，本地进程内模式保留原有行为。
- 不包含凭据存储、轮换或吊销库。Expiry 字段只记录边界。

## 参见

- [`authz` 包](authz.md) · [`errs` 包](errs.md)
