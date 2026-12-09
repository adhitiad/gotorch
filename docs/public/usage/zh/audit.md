# `audit` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/audit`

## 概述

audit 包以哈希链存储结构化安全审计记录，涵盖授权决策、配额拒绝、工件访问、认证失败与管理动作。保留量有界，完整性可在以最后被淘汰记录的哈希为锚的保留后缀上验证，导出为 JSON Lines 快照。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	store, err := audit.NewStore(audit.Config{})
	if err != nil {
		panic(err)
	}
	engine, err := authz.NewEngineWithOptions(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}}}, authz.EngineOptions{Recorder: store})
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
	_ = engine.Evaluate(p, authz.ActionDocumentRead, res)
	if err := store.Verify(ctx); err != nil {
		panic(err)
	}
	fmt.Println(store.Head().Retained) // 1
}
```

## 契约

- 每条记录都以哈希链接到前一条。`Verify` 可检测保留集合内的内容篡改、中间记录删除与顺序变更。
- 保留为有界 FIFO 环。最后被淘汰记录的锚点哈希使保留后缀完整可验证；请在淘汰超过您的保留需求前定期导出。
- 在保留窗口内按 event ID 幂等追加，前提是重放内容完全一致：重放返回已存储记录且不重复。以不同内容复用 event ID 会被拒绝为冲突，而不是静默返回旧记录。
- 决策记录携带 `DecisionRef`（policy 版本、原因码、规则索引）。`ExplainDecision` 将其渲染为一句话，仅使用固定原因文本，绝不使用请求、资源或 principal 的值。
- `RecordDecision` 会净化无效的 action、resource 或 actor 字段，确保拒绝仍被记录。跨租户决策归入资源租户，并在 details 中保留 actor 租户。
- 记录从不包含 prompt、文档内容、工具输出、secret 或 secret 哈希。细节字段仅为有界元数据。
- 内置 recorder 把 authz 决策、配额拒绝与凭据生命周期事件接入 store；gateway 审计 sink 可通过 `GatewayAuditSink` 桥接。

## 限制

- 实验性质：状态为内存且有界。持久化、持钥签名与头部哈希的外部锚定由应用通过导出负责。
- 仅靠哈希链无法检测尾部截断；请按计划把 `Head` 与您最后导出的锚点比较。

## 参见

- [`authz` 包](authz.md) · [`quota` 包](quota.md) · [`credential` 包](credential.md) · [`metering` 包](metering.md)
