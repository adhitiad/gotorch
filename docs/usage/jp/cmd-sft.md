# `cmd/sft` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/sft/main.go` · フェーズ: P8

## 概要

小さなモデル、MSE 損失、SGD を使用した手動の supervised fine-tuning（SFT）の例です。データセットはコード内の決定的なフィクスチャであり、ファイルやネットワークからは読み込みません。

## 使い方

```bash
go run ./cmd/sft
```

例示されている主な流れ:

```go
tape := autograd.NewTape()
defer tape.Close()

ctx, err := nn.NewContext(tape)
if err != nil {
	return err
}
if err := nn.RegisterOperations(tape); err != nil {
	return err
}

optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
if err != nil {
	return err
}
defer optimizer.Close()
```

## 契約

- 各サンプルは入力に対して `requiresGrad = true` で forward し、損失は `nn.NewMSELoss` で計算します。
- `tape.Backward` の後に `optimizer.Step(ctx, optim.Parameters(model))` を呼び出します。
- ステップ間で `tape.ZeroGrad()` を呼び出し、バッチをまたいで勾配が蓄積されないようにします。
- エポック末尾の `fmt.Printf` は `avg_loss` を表示します。同じフィクスチャに対して出力は決定的です。

## 制限

- これは `training.SFTTrainer` ではありません。autograd の契約を示すために手動のループを書いています。
- チェックポイント、早期停止、勾配クリッピング、混合精度はありません。
- データセットは合成データであり、P6 の指示形式を表すものではありません。

## 関連項目

- [`training` パッケージ](training.md)
- [`optim` パッケージ](optim.md)
- [`cmd/dpo` の例](cmd-dpo.md)
