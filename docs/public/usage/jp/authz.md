# `authz` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/authz`

## 概要

authz パッケージは、型付けされたアクションとリソースに対してバージョン付きでデフォルト拒否の認可ポリシーを評価します 。`identity.Principal` 値とテナント所有者を持つ `Resource` 値を組み合わせ、ロールおよび属性ベースのルールを適用し、明示的な無効化を備えた上限付きの決定キャッシュを追加します。

## 使用法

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

## 契約

- デフォルト拒否: 一致する許可ルールがなければ拒否されます。一致する拒否ルールは常に許可ルールに優先します。
- クロステナント ゲート: Principal のテナントがリソース所有者のテナントと異なる場合、そのルールが `CrossTenant: true` を明示しない限り、ルールは一致しません。
- 期限切れまたは未認証の Principal は、どのルールが実行される前に拒否されます。無効なアクションとリソースは安定した理由コードで拒否されます。
- `UpdatePolicy` はポリシー スナップショットをアトミックに交換し、決定キャッシュをクリアします。`InvalidateTenant` は指定テナントのキャッシュ済み決定を削除します。
- モデル出力ではケーパビリティを追加できません: 評価は認証済み Principal 以外の呼び出し元権限を受け付けず、リソース属性によって Principal が持たないロールを付与することもできません。
- `AuthorizeContext` は `identity.RequirePrincipal` を使ってコンテキストから Principal を読み取ります。保護されたデータの読み取りや高コスト リソースの割り当て前に呼び出してください。

## 制約

- Experimental: 現在は評価のみです。quota マネージャーがオペレーター上書きのために使用します。HTTP エンドポイントごとのポリシー配線は今後の作業です。
- ポリシーはインメモリ値です。ファイル形式、署名、ポリシー ドキュメントの配布はこのパッケージの範囲外です。
- クォータ、使用量計測、監査シンクはありません 。

## 関連項目

- [`identity` パッケージ](identity.md) · [`errs` パッケージ](errs.md)
