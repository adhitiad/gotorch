# `cmd/inference` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/inference/main.go` · フェーズ: P8

## 概要

小さな MLP（`Linear(4,8) -> ReLU -> Linear(8,1)`）による Go のみの推論例です。モデルはシード `42` から決定的な重みで構築され、Python、CGo、外部の重みファイルは使用しません。

## 使い方

```bash
go run ./cmd/inference
```

モデルを組み立てるために使用したコード抜粋:

```go
type mlp struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newMLP(rngSeed int64) (*mlp, error) {
	base, err := nn.NewModule("mlp")
	if err != nil {
		return nil, err
	}
	rng := nn.NewRNG(rngSeed)
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{In: 4, Out: 8, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return nil, err
	}
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{In: 8, Out: 1, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc1); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(relu); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc2); err != nil {
		return nil, err
	}
	return &mlp{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}
```

## 契約

- 入力は `[2, 4]` の形状（`2` サンプル、`4` 特徴）を持つ `Float32` テンソルです。
- 層が微分可能操作を記録できるよう、forward の前に `nn.RegisterOperations(tape)` を呼ぶ必要があります。
- `tape.NewVariable(inputTensor, false)` は入力が勾配を必要としないことを示します。
- 出力には出力の形状と予測値が表示され、同じシードに対して決定的です。

## 制限

- この例は `src/inference.Session` を使用せず、モデルの配線を直接示しています。
- トークナイザ、チェックポイントのローダー、並行 serving はありません。
- 重みはディスクに保存されず、実行ごとにシードから再初期化されます。

## 関連項目

- [`inference` パッケージ](inference.md)
- [`nn` パッケージ](nn.md)
- [`autograd` パッケージ](autograd.md)
