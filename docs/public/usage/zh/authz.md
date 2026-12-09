# `authz` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/authz`

## 概述

authz 包对类型化的 action 与 resource 执行带版本、默认拒绝的授权 policy。它把 `identity.Principal` 值与携带租户所有者的 `Resource` 值结合，应用基于角色与属性的规则，并提供带显式失效机制的有界决策缓存。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	engine, err := authz.NewEngine(authz.Policy{
		Version: 1,
		Rules: []authz.Rule{{
			Effect:  authz.EffectAllow,
			Actions: []authz.Action{authz.ActionDocumentRead},
		}},
	})
	if err != nil {
		panic(err)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		AuthMethod: identity.AuthAPIKey,
	}
	res := authz.Resource{
		Kind:  authz.ResourceDocument,
		ID:    "doc-1",
		Owner: identity.ResourceOwner{TenantID: "tenant-a"},
	}
	fmt.Println(engine.Evaluate(p, authz.ActionDocumentRead, res).Allowed) // true
}
```

## 契约

- 默认拒绝：没有匹配的 allow 规则即拒绝。匹配的 deny 规则永远优先于任何 allow 规则。
- 跨租户门禁：principal 的 tenant 与 resource 所有者不同时，规则永不匹配，除非规则显式设置 `CrossTenant: true`。
- 已过期或未认证的 principal 在任何规则执行前即被拒绝。无效的 action 与 resource 以稳定的原因码拒绝。
- `UpdatePolicy` 以原子方式替换 policy 快照并清空决策缓存。`InvalidateTenant` 删除指定租户的缓存决策。
- 模型输出不能增加能力：评估不接受 principal 本身之外的调用方权限，resource 属性也不能赋予 principal 其不具备的角色。
- `AuthorizeContext` 通过 `identity.RequirePrincipal` 从上下文读取 principal；应在读取受保护数据或分配昂贵资源之前调用。

## 限制

- 实验性质：目前只有评估逻辑。quota 管理器在操作员覆盖时使用它；HTTP 端点的逐项 policy 接入仍是后续工作。
- Policy 是内存值。文件格式、签名与 policy 文档分发不属于本包。
- 不包含配额、使用计量或审计接收器。

## 参见

- [`identity` 包](identity.md) · [`errs` 包](errs.md)
