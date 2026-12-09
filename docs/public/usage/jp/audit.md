# `audit` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/audit`

## 概要

audit パッケージは、認可の決定、クォータ拒否、アーティファクト アクセス、認証失敗、管理操作を対象とする構造化セキュリティ監査レコードをハッシュ チェーンで保存します。保持には上限があり、整合性は最後に追い出されたレコードのハッシュをアンカーとする保持済みサフィックスで検証でき、エクスポートは JSON Lines スナップショットです。

## 使用法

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

## 契約

- すべてのレコードは前任者にハッシュで連結されます。`Verify` は保持セット内での内容改ざん、途中レコードの削除、順序変更を検出します。
- 保持は上限付き FIFO リングです。最後に追い出されたレコードのアンカー ハッシュにより、保持済みサフィックスは完全に検証可能に保たれます。追い出しが保持要件を超える前に定期的にエクスポートしてください。
- 追加は保持ウィンドウ内で、再送内容が同一であればイベント ID ごとに冪等です。再送では保存済みレコードが返され、重複しません。同じイベント ID を異なる内容で再利用すると、競合として拒否され、古いレコードが黙って返されることはありません。
- 決定レコードには `DecisionRef` (ポリシー バージョン、理由コード、ルール index) が含まれます。`ExplainDecision` はこれを、リクエスト、リソース、Principal の値ではなく固定の理由テキストだけを使って1文にレンダリングします。
- `RecordDecision` は無効な action、resource、actor フィールドを浄化するため、拒否は引き続き記録されます。クロステナントの決定はリソースのテナントに記録され、actor のテナントは details に保持されます。
- レコードにプロンプト、ドキュメント内容、ツール出力、シークレット、シークレット ハッシュが含まれることはありません。詳細フィールドは上限付きメタデータのみです。
- 内蔵レコーダーは authz の決定、クォータ拒否、クレデンシャル ライフサイクル イベントをストアに配線します。gateway の監査シンクは `GatewayAuditSink` でブリッジできます。

## 制約

- Experimental: 状態はインメモリで上限付きです。永続化、鍵保持による署名、ヘッド ハッシュの外部アンカリングはエクスポートを通じたアプリケーションの責務です。
- ハッシュ チェーンだけでは末尾切り捨てを検出できません。`Head` を最後にエクスポートしたアンカーと定期的に比較してください。

## 関連項目

- [`authz` パッケージ](authz.md) · [`quota` パッケージ](quota.md) · [`credential` パッケージ](credential.md) · [`metering` パッケージ](metering.md)
