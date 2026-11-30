# GoTorch 使用指南 — 中文

本文档介绍如何使用**整个** GoTorch 代码库：`src/` 下的 24 个包、根门面（facade）以及 `cmd/` 下的 5 个可执行程序。每个主题对应一个页面。状态取自 [`docs/TASK.md`](../../TASK.md)，而不只是依据文件是否存在或接口是否定义。

## 状态

- `Implemented（已实现）`：相关任务在 `docs/TASK.md` 中已标记 `[x]`，且页面示例使用了实际可用的 API。
- `部分实现`：部分 API 可用，其余仍在规划中。
- `计划中`：尚无实现；示例已标注**假设性 / 无法编译**。
- `不属于 P0–P13 规范任务列表`：包已存在且已实现，但没有 P0–P13 的任务 ID。

1.0 之前 API 可能发生变化。参见 [P0 API 评审](../../P0_API_REVIEW.md)。

## 根门面

| 主题 | 状态 | 导入 |
| --- | --- | --- |
| [`gotorch`](root.md) | Implemented（已实现） | `github.com/adhitiad/gotorch` |

## `src/` 包

| 主题 | 状态 | 阶段 |
| --- | --- | --- |
| [`autograd`](autograd.md) | Implemented（已实现） | P2 |
| [`compiler`](compiler.md) | Implemented（已实现） | P7 |
| [`compute`](compute.md) | Implemented（已实现） | P3 |
| [`data`](data.md) | Implemented（已实现） | P6 |
| [`device`](device.md) | Implemented（已实现，不属于 P0–P13 规范任务列表） | — |
| [`distributed`](distributed.md) | Implemented（已实现） | P0 + P10 |
| [`dtype`](dtype.md) | Implemented（已实现） | P0 |
| [`errs`](errs.md) | Implemented（已实现） | P0 |
| [`generation`](generation.md) | Implemented（已实现） | P8 |
| [`inference`](inference.md) | Implemented（已实现） | P8 |
| [`interop`](interop.md) | 部分实现 | P11 |
| [`memory`](memory.md) | Implemented（已实现） | P4 |
| [`nn`](nn.md) | Implemented（已实现） | P5 |
| [`optim`](optim.md) | Implemented（已实现） | P5 |
| [`peft`](peft.md) | Implemented（已实现） | P5 |
| [`platform`](platform.md) | Implemented（已实现） | P0 |
| [`quantization`](quantization.md) | Implemented（已实现） | P9 |
| [`runtime`](runtime.md) | Implemented（已实现） | P0 |
| [`scheduler`](scheduler.md) | Implemented（已实现） | P4 |
| [`shape`](shape.md) | Implemented（已实现） | P0/P1 |
| [`storage`](storage.md) | Implemented（已实现） | P0/P1 |
| [`tensor`](tensor.md) | Implemented（已实现） | P1 |
| [`training`](training.md) | Implemented（已实现） | P8 |
| [`transformer`](transformer.md) | Implemented（已实现） | P5 |

## `cmd/` 可执行程序

| 主题 | 状态 | 命令 |
| --- | --- | --- |
| [`gotorch`](cmd-gotorch.md) | Implemented（已实现） | `go run ./cmd/gotorch` |
| [`inference`](cmd-inference.md) | Implemented（已实现） | `go run ./cmd/inference` |
| [`sft`](cmd-sft.md) | Implemented（已实现） | `go run ./cmd/sft` |
| [`lora`](cmd-lora.md) | Implemented（已实现） | `go run ./cmd/lora` |
| [`dpo`](cmd-dpo.md) | Implemented（已实现） | `go run ./cmd/dpo` |

## 其他语言

- [Indonesia](../id/README.md)
- [English](../en/README.md)
- [日本語](../jp/README.md)
- [中文](README.md)（当前）

## 说明

本文档不新增或修改任何 API。未完成模块的示例均有清晰标注，不应视为已生效的契约。规范契约始终位于 `docs/TASK.md`、`docs/CORE_CONTRACTS.md` 及相关阶段文档中。

GPU、TPU 和 NPU 的执行**尚不支持**。`device.Deteksi()` 只能被动报告 GPU 信息。加速器支持属于未来规划，在 `docs/TASK.md` 中尚未列为 P0–P13 任务。
