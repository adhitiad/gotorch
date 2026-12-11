# `distributed` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/distributed`

## 概要

`distributed` は run/worker の識別、メンバーシップ、リソース制限、トランスポートと集合操作、DDP、状態のシャーディング、分散チェックポイントを提供します。ローカル操作はネットワークを使用せず、分散パスは明示的です。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/distributed"
)

func main() {
	id := distributed.Identity{
 RunID: "run-42",
 WorkerID: "worker-0",
 Rank: 0,
 WorldSize: 2,
 Epoch: 1,
	}
	if err := id.Validate; err != nil {
 panic(err)
	}

	world := distributed.WorldID{RunID: distributed.RunID("run-42"), Epoch: 1, WorldSize: 2}
	membership := distributed.NewMembership(world)
	added, err := membership.Register(id)
	if err != nil {
 panic(err)
	}
	fmt.Println(added, membership.Len(), membership.Version)

	limits := distributed.DefaultResourceLimits()
	fmt.Println(limits.Validate(), distributed.MaxMessageSize)

	ranges, err := distributed.ShardRanges(distributed.ShardLayoutContiguous, 2, 10)
	if err != nil {
 panic(err)
	}
	fmt.Println(ranges)
}
```

## 契約

- `Identity` は `(RunID, WorkerID, rank, worldSize, epoch)` の組です。`Validate` は空または矛盾する値を `errs.ErrInvalidDistributedID` で拒否します。
- `Membership` は変更ごとにバージョンを記録します。`Snapshot` は変更によって反復処理が壊れないよう、識別子を返します。
- `ResourceLimits` はメッセージ/テンソルのサイズ、rank 数、タイムアウトを制限します。`IsResourceLimit` は `ResourceLimitError` を識別します。
- 集合操作（`Broadcast`、`AllReduce`、`Reduce`、`AllGather`、`ReduceScatter`、`Barrier`）は明示的な rank/worldSize と締切用の `context.Context` を持つ `CollectiveEngine` を使用します。
- ネットワーク endpoint にはクライアント証明書検証付き TLS が必須です。`AllowInsecure`、`NoopAuthenticator`、`NoopTransport` はテスト専用です。
- チェックポイントはマニフェストとともに書き出され（`SaveWithManifest`）、再開時に検証されます（`ValidateForResume`）。

## 制限

- `TCPTransport` はネットワーク制御メッセージと集合操作に利用できます。ネットワーク endpoint にはクライアント証明書検証付き TLS が必須で、`AllowInsecure` はローカルテスト専用です。
- パラメータのシャーディングは実験的であり、収集（gathering）の制限を設定する必要があります（`ShardRecoveryLimits`）。
- ローカル操作が暗黙にネットワークを使用することはありません。

## 関連項目

- [分散処理ガイド](../../guides/DISTRIBUTED.md)
- [`training` パッケージ](training.md) · [`data` パッケージ](data.md)
