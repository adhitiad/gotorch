# `cmd/sft` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/sft/main.go` · 迭代：the training and inference runtime

## 概述

纯 Go 的因果语言模型端到端监督微调（SFT）：通过已通过 TASK_32 资格验证的加载器读取 Hugging Face SafeTensors 检查点，使用版本化聊天模板渲染的 JSONL 指令数据进行训练，写出可恢复的训练检查点，然后重新加载 SFT 后的模型进行评估和简短贪心续写。数据集 collate 输出与位置对齐的 `-100` 忽略标签；训练器的因果损失用前一位置的 logits 训练每个标签。

## 用法

```bash
go run ./cmd/sft \
  -checkpoint-dir /path/to/hf-snapshot \
  -tokenizer /path/to/tokenizer.json \
  -dataset data.jsonl \
  -out sft-checkpoint.bin \
  -epochs 2 -lr 0.01 \
  -tokenizer-revision <tokenizer-revision>
```

必填标志：`-checkpoint-dir`（含 `config.json` 与 `model.safetensors` 的快照目录）、`-tokenizer`（ByteLevel `tokenizer.json`）、`-dataset`（每行含 `instruction`/`input`/`output` 的 JSONL）、`-out`（训练检查点路径）、`-tokenizer-revision`（写入检查点的显式 tokenizer 身份）。可选：`-epochs`、`-lr`、`-seed`、`-batch-size`、`-accum-steps`、`-max-len`、`-template`（默认 `chatml/1`，也支持 `llama3/1`）、`-source-revision`（默认为检查点目录基名）。畸形或超限的数据集记录会被 collate 拒绝，而不是被截断。

输出行：`model architecture=...`、每 epoch 一行 `epoch N loss=...`、`checkpoint saved path=...`、`reloaded=true eval_loss=...`，以及在重载模型上对第一条数据集提示做贪心解码的 `inference continuation="..."`。端到端流程由 `cmd/sft` 中的 `TestSFTCLIEndToEnd` 覆盖，它在临时目录中生成一个小型 tied Llama 检查点 fixture（无网络、无 Python）。

## 契约

- 加载是严格的：缺失/不兼容的权重、词表或特殊 token 会在任何模型发布前失败；恢复时训练检查点身份（源修订、tokenizer 修订、模板版本、架构）必须匹配，否则恢复会在 live 状态变更前被拒绝。
- 训练仅使用 eager forward/backward 路径（float32 目标）。packed 的仅前向 head/embedding 会被拒绝。
- 训练检查点恢复模型、优化器（含学习率）、调度器、采样器、recipe RNG 与进度。tape 梯度与开放的累积组不被恢复；检查点仅在 `Train` 调用之间、优化器步边界处保存。
- 重载模型是全新加载再加上 `Restore`；评估与贪心推理运行在恢复后的权重上。

## 限制

- 仅 float32；不主张混合精度、编译 backward 或分布式训练。
- tape 图节点会累积到 tape 关闭为止（小型资格 fixture 上约 151 个节点/步）；超长运行需要未来的 autograd pruning 工作。
- `-dataset` 最多在内存中物化 100 万条记录（受 data engine 的 source-dataset 合同限制）。
- 小型 fixture 上的损失下降只证明该路径的记忆能力，不代表通用模型质量。

## 参见

- [`training` 包](training.md)
- [`optim` 包](optim.md)
- [`cmd/dpo` 示例](cmd-dpo.md)
