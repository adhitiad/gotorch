# `quota` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/quota`

## 概要

quota パッケージは、トランザクション型の複数ディメンション予約によってテナントごとのリソース予算を強制します。対象はリクエスト、同時実行、トークン、キュー、メモリ バイト数、マップ済みバイト数、KV キャッシュ バイト数、ドキュメント、ツール呼び出しです。制限はインフライト ゲージ、固定ウィンドウ、トークン バケットを組み合わせます。テナントは常にコンテキスト内の認証済み Principal から取得します。

## 使用法

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func main() {
	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionRequests:    {WindowLimit: 100, Window: time.Minute},
			quota.DimensionConcurrency: {MaxInFlight: 8},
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
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		panic(err)
	}
	res, err := manager.Reserve(ctx, map[quota.Dimension]int64{
		quota.DimensionRequests:    1,
		quota.DimensionConcurrency: 1,
	}, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		panic(err)
	}
	defer res.Release()
	fmt.Println(manager.Usage("tenant-a").Gauge[quota.DimensionConcurrency]) // 1
}
```

## 契約

- 予約はディメンション間でアトミックです。いずれかのディメンションが制限を超えると、どのディメンションにも課金されません。
- ゲージ コストは `Release` 時、またはリースの有効期限切れ時に返却されます。ウィンドウとトークン バケットの消費はウィンドウ終了まで記録されるため、リトライで同じ許可枠を再生することはできません。
- 同じテナントで冪等キーを使い回すと、ウィンドウやレートのディメンションを再課金せずに同じ予約が返されます。キーは同じでコストまたは bypass オプションが異なる場合は拒否されます。
- 拒否時にはディメンション、制限、再試行の目安を含む `*quota.ExceededError` が返されます。これは `quota.ErrQuotaExceeded` と `errs.ErrResourceExhausted` の両方に一致します。
- `BypassLimits` (オペレーター上書き) はフェイルクローズです。設定された authz エンジンがクォータ上書きアクションを許可する必要があり、上書きされたコストも `Usage` に記録されます。
- `WithReservation` は、ラップされた関数が戻ったとき、失敗したとき、またはコンテキストがキャンセルされたときに予約を解放します。`ReserveMemory` はテナントのメモリ バイト予算とグローバル メモリ予算をトランザクションで組み合わせます。

## 制約

- Experimental: quota マネージャーが設定され、認証済み Principal がコンテキストにある場合、inference スケジューラーは予算を強制します。gateway の HTTP リクエストは引き続き gateway のテナント リミッターを使用します。空のデフォルト予算は無制限を意味し、オペレーターが意識的に選択する必要があります。
- 状態は `Manager` インスタンスごとのインメモリです。複数プロセス間で1つの予算を強制するには、統合レイヤーに共有バックエンドが必要です。

## 関連項目

- [`identity` パッケージ](identity.md) · [`authz` パッケージ](authz.md) · [`memory` パッケージ](memory.md)
