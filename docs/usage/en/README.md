# GoTorch usage guide — English

This documentation explains how to use the **entire** GoTorch codebase: 24 packages in `src/`, the root facade, and 5 executables in `cmd/`. Each topic has one page. Statuses come from [`docs/TASK.md`](../../TASK.md), not merely from the existence of a file or interface.

## Status

- `Implemented`: the corresponding task is `[x]` in `docs/TASK.md` and the examples on the page use APIs that are actually available.
- `Partial`: some APIs are available, others are still planned.
- `Planned`: no implementation yet; examples are labeled **hypothetical / not compilable**.
- `outside the canonical P0–P13 task list`: the package exists and is implemented, but has no P0–P13 task ID.

Before 1.0, APIs may change. See the [P0 API review](../../P0_API_REVIEW.md).

## Root facade

| Topic | Status | Import |
| --- | --- | --- |
| [`gotorch`](root.md) | Implemented | `github.com/adhitiad/gotorch` |

## `src/` packages

| Topic | Status | Phase |
| --- | --- | --- |
| [`autograd`](autograd.md) | Implemented | P2 |
| [`compiler`](compiler.md) | Implemented | P7 |
| [`compute`](compute.md) | Implemented | P3 |
| [`data`](data.md) | Implemented | P6 |
| [`device`](device.md) | Implemented (outside the canonical P0–P13 task list) | — |
| [`distributed`](distributed.md) | Implemented | P0 + P10 |
| [`dtype`](dtype.md) | Implemented | P0 |
| [`errs`](errs.md) | Implemented | P0 |
| [`generation`](generation.md) | Implemented | P8 |
| [`inference`](inference.md) | Implemented | P8 |
| [`interop`](interop.md) | Partial | P11 |
| [`memory`](memory.md) | Implemented | P4 |
| [`nn`](nn.md) | Implemented | P5 |
| [`optim`](optim.md) | Implemented | P5 |
| [`peft`](peft.md) | Implemented | P5 |
| [`platform`](platform.md) | Implemented | P0 |
| [`quantization`](quantization.md) | Implemented | P9 |
| [`runtime`](runtime.md) | Implemented | P0 |
| [`scheduler`](scheduler.md) | Implemented | P4 |
| [`shape`](shape.md) | Implemented | P0/P1 |
| [`storage`](storage.md) | Implemented | P0/P1 |
| [`tensor`](tensor.md) | Implemented | P1 |
| [`training`](training.md) | Implemented | P8 |
| [`transformer`](transformer.md) | Implemented | P5 |

## `cmd/` executables

| Topic | Status | Command |
| --- | --- | --- |
| [`gotorch`](cmd-gotorch.md) | Implemented | `go run ./cmd/gotorch` |
| [`inference`](cmd-inference.md) | Implemented | `go run ./cmd/inference` |
| [`sft`](cmd-sft.md) | Implemented | `go run ./cmd/sft` |
| [`lora`](cmd-lora.md) | Implemented | `go run ./cmd/lora` |
| [`dpo`](cmd-dpo.md) | Implemented | `go run ./cmd/dpo` |

## Other languages

- [Indonesia](../id/README.md)
- [English](README.md) (Current)
- [日本語](../jp/README.md)
- [中文](../zh/README.md)

## Notes

This documentation adds or changes no APIs. Examples for unfinished modules are clearly labeled and must not be treated as current contracts. The canonical contracts remain in `docs/TASK.md`, `docs/CORE_CONTRACTS.md`, and the relevant phase documentation.

GPU, TPU and NPU execution is **not supported yet**. `device.Deteksi()` can only report GPU information passively. Accelerator support is a future plan and is not represented as a P0–P13 task in `docs/TASK.md`.
