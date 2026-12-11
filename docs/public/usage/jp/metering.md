# `metering` パッケージ

> ステータス: `Experimental` · インポート: `github.com/adhitiad/gotorch/src/metering`

## 概要

metering パッケージは、トークン、モデル時間、リクエスト、ストレージ、選択したリソース測定を対象とするバージョン付き使用量イベントを記録します。すべてのイベントにプロビナンス (measured、estimated、derived)、ソース、測定区間が含まれます。コレクターは冪等に重複を排除し、プロビナンスごとに分離された上限付き集計を維持します。

## 使用法

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/metering"
)

func main() {
	collector, err := metering.NewCollector(metering.Config{})
	if err != nil {
		panic(err)
	}
	start := time.Unix(3600, 0).UTC()
	_, err = collector.Record(context.Background(), metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "evt-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: start,
		IntervalEnd:   start.Add(time.Second),
		OccurredAt:    start.Add(time.Second),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(collector.Aggregates()[0].Total) // 100
}
```

## 契約

- 現在のバージョン以外のスキーマは拒否されます。各種類には固定の単位が1つずつあり、不一致の単位と負の値は拒否されます。
- 配信は (tenant, event ID) ごとに冪等です。同一内容のリプレイは重複として報告され、二重に数えられることはありません。一方、ID が同じで内容が異なる場合は競合として拒否されます。
- 集計キーはテナント、種類、プロビナンス、ソース、モデル、時間バケットで構成されるため、measured、estimated、derived が1つの合計に混ざることはありません。
- 保持されるイベントと集計には上限があります。追い出しは FIFO で、`Stats` に数えられます。より広い重複排除ウィンドウが必要な生成元は、エクスポートするか ID をより長く保持する必要があります。
- エクスポートはアプリケーション所有の宛先のみを使います: `Exporter` インターフェース、`io.Writer` への JSON Lines エクスポーター、集計の直接 JSONL 書き出しです。決済プロセッサや課金ベンダーが関わることはありません。

## 制約

- Experimental: gateway、inference、quota の生成元はまだ配線されていません。このパッケージはイベント契約、コレクター、エクスポーターを提供します。
- 状態はインメモリで上限付きです。永続ストレージとプロセス間配信の保証は、そのエクスポーターを通じてアプリケーションが担います。

## 関連項目

- [`identity` パッケージ](identity.md) · [`quota` パッケージ](quota.md) · [`observability` パッケージ](observability.md)
