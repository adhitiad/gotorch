# `identity` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/identity`

## 概要

identity パッケージはマルチテナント ガバナンス  向けに、信頼済みのアイデンティティ契約を定義します: `TenantID`、`Principal`、`ServiceIdentity`、`ResourceOwner`、`RequestContext`、および `context.Context` を介した検証済みの伝播です。認証自体は行いません。すべての値は信頼済みの認証境界が生成する必要があります。

## 使用法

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

## 契約

- Principal は信頼済みの境界でのみ生成できます: クレデンシャル認証器、検証済みピア、または信頼済みのインプロセス アプリケーション コードです。アイデンティティをリクエスト本文、未認証ヘッダー、ドキュメント内容、モデル出力から取得してはいけません。
- `PrincipalLocal` を除くすべての Principal の種類には `TenantID` が必要です。ローカル Principal の空テナントは、ポリシーがクロステナント アクセスを明示的に許可しない限り、どのテナント リソースにも一致しません。
- 識別子には上限があります (128 バイト、ワーカや実行 ID は 256 バイト)。有効な UTF-8 でなければならず、制御文字や前後の空白を含めることはできません。
- `WithPrincipal` と `WithRequestContext` は挿入時に検証を行い、コピーを保存します。有効な Principal がない場合、`RequirePrincipal` は `errs.ErrUnauthenticated` を返します。
- `ResourceOwner` は常に正確に 1 つのテナントを名指しし、判明している場合は所有者 Principal または Service も記録します。

## 制約

- Experimental: 認証済み Principal がコンテキストにある場合、gateway、registry、RAG、workflow、inference スケジューラー、generation、gateway ルーティングの境界がこれらの型を強制します。ない場合はローカルなインプロセス モードが従来の動作を維持します。
- クレデンシャル保存、ローテーション、失効ストアはありません 。有効期限フィールドは境界を記録するだけです。

## 関連項目

- [`authz` パッケージ](authz.md) · [`errs` パッケージ](errs.md)
