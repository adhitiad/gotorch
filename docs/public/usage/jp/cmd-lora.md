# `cmd/lora` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/lora/main.go`

## 概要

ベースの重みを凍結し、線形層で LoRA アダプタを学習する例です。学習可能パラメータ数、損失、アダプタ適用後の forward 結果を表示します。

## 使い方

```bash
go run ./cmd/lora
```
核となるコード抜粋:

```go
if err := peft.Freeze(base); err != nil {
	return err
}
adapter, err := peft.NewAdapter("adapter")
if err != nil {
	return err
}
lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
	Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
})
if err != nil {
	return err
}
trainable, err := peft.TrainableParameters(adapter)
if err != nil {
	return err
}
fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())
```

## 契約

- `peft.Freeze` はベースのパラメータの `RequiresGrad` を false に変更します。
- `TrainableParameters` は引き続き勾配を必要とするパラメータ、つまりアダプタのみを数えます。
- `adapter.WrapLinear` はベース層の呼び出しを `LoRALinear` に置き換えます。
- `Merge` / `Unmerge` は利用可能ですが、この例では呼ばれません。重みの結合状態は `IsMerged` で確認できます。

## 制限

- この例はアダプタ状態をディスクに保存せず、`training.SFTTrainer` も使用しません。モデルベースの LoRA 学習と独立したアダプタファイルはライブラリ API（`training.NewLoadedModelRecipeWithAdapter`、`peft.SaveAdapterFile`）であり、この実行可能ファイルのフラグではありません。
- この実行可能ファイルには QLoRA の統合はありません。`src/quantization.QLoRALayer` を参照してください。
- 損失と出力は固定シードに依存しており、実データによるものではありません。

## 関連項目

- [`peft` パッケージ](peft.md)
- [`quantization` パッケージ](quantization.md)
- [`cmd/sft` の例](cmd-sft.md)
