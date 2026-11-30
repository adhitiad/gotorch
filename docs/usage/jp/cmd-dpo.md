# `cmd/dpo` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/dpo/main.go` · フェーズ: P8

## 概要

policy モデルと reference モデルによる手動の Direct Preference Optimization（DPO）の例です。`chosen` / `rejected` のペアは決定的なフィクスチャであり、損失は固定の beta で計算します。

## 使い方

```bash
go run ./cmd/dpo
```

使用するデータの形:

```go
type pair struct {
	chosen   []int64
	rejected []int64
}

samples := []pair{
	{[]int64{1, 2, 3}, []int64{4, 5}},
	{[]int64{6, 7}, []int64{8, 9}},
}
```

## 契約

- policy モデルと reference モデルは同じアーキテクチャで構築され、reference はオプティマイザによって更新されません。
- 各ペアについて、`chosen` と `rejected` に対する policy/reference の logits を計算し、`beta` を用いて DPO 損失を求めます。
- 勾配は policy にのみ流れ、`optimizer.Step` は policy のパラメータを使用します。
- 最終出力はエポックごとの平均損失と `beta` の値を表示し、同じフィクスチャに対して決定的です。

## 制限

- これは小さなテンソルによる数値デモであり、`training.DPOTrainer` でも言語モデルでもありません。
- トークナイザ、JSONL データセット、チェックポイント、実際の選好評価はありません。
- この実行可能ファイルでは `training.DPOSample` 契約は使用されていません。

## 関連項目

- [`training` パッケージ](training.md)
- [`data` パッケージ](data.md)
- [`cmd/sft` の例](cmd-sft.md)
