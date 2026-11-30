# `cmd/inference` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/inference/main.go` · 迭代：the training and inference runtime

## 概述

纯 Go 的小型 MLP 推理示例：`Linear(4,8) -> ReLU -> Linear(8,1)`。模型使用由种子 `42` 生成的确定性权重；不依赖 Python、CGo 或外部权重文件。

## 用法

```bash
go run ./cmd/inference
```
用于构建模型的核心代码片段如下：

```go
type mlp struct {
	*nn.ModuleBase
	fc1 *nn.Linear
	relu *nn.Activation
	fc2 *nn.Linear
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

## 契约

- 输入是形状为 `[2, 4]` 的 `Float32` 张量（两个样本，四个特征）。
- forward 之前必须调用 `nn.RegisterOperations(tape)`，以便各层记录微分操作。
- `tape.NewVariable(inputTensor, false)` 表示输入不需要梯度。
- 打印结果包括输出形状和预测值；相同种子下二者都是确定性的。

## 限制

- 本示例未使用 `src/inference.Session`，而是直接演示模型的组装。
- 没有 tokenizer、checkpoint 加载器或并发服务。
- 权重不写入磁盘；每次执行都会从种子重新初始化。

## 参见

- [`inference` 包](inference.md)
- [`nn` 包](nn.md)
- [`autograd` 包](autograd.md)
