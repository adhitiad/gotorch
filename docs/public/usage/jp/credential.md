# `credential` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/credential`

## 概要

credential パッケージは、クライアント API キー、サービス/ワーカー トークン、ツール シークレットに対するスコープ付きクレデンシャルとクレデンシャル プロバイダーを提供します。インメモリの静的プロバイダーはクレデンシャルの発行、認証、ローテーション、取り消しを行います。外部シークレット マネージャーは `Provider` インターフェース経由で接続します。

## 使用法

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

## 契約

- 保存されるのはシークレットの SHA-256 ハッシュのみです。比較は、ローテーションの重複期間中の旧シークレットも含め、登録済みのすべてのクレデンシャルに対して定数時間で行われます。
- 取り消し済み、有効期限切れ、まだ有効でないクレデンシャルは、個別のセンチネルで拒否されます。これらは `errs.ErrUnauthenticated` もラップします。エラーメッセージに提示されたシークレットが含まれることはありません。
- ローテーションでは新しいシークレットが発行され、旧シークレットは設定された重複期間中は有効です (その認証は `ViaPreviousSecret` とマークされます)。取り消し済みまたは期限切れのクレデンシャルはローテーションできません。
- スコープは最小権限の原則に従います: サービス クレデンシャルは明示的な authz アクションを持ち、ツール クレデンシャルは1つのツール名と明示的なシークレット スコープに縛られ、空のアクション リストは何も付与しません。
- 発行されたシークレットは `String`、`GoString`、JSON エンコードで秘匿されます。クレデンシャル メタデータにシークレットやハッシュが含まれることはなく、ログ記録やシリアライズが安全です。
- 外部シークレット マネージャーは `Provider` インターフェースの後ろにある任意のアダプターです。このパッケージはベンダー SDK やネットワーク呼び出しを必要としません。

## 制約

- Experimental: 静的プロバイダーはプロセスごとのインメモリであり、独自の永続化機能はありません。
- gateway のクライアント キーとワーカ トークンのストアはまだ採用されていません。このパッケージに配線されるまでは既存のローテーションと有効期限の動作を維持します。

## 関連項目

- [`identity` パッケージ](identity.md) · [`authz` パッケージ](authz.md) · [`hub` パッケージ](hub.md)
