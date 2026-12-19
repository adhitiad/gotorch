# GoTorch usage guide - Bahasa Indonesia

This guide covers 57 documented packages in `src/`, the root facade and 11 executables in `cmd/`. Each topic has one page. Status values describe shipped APIs only.

## Root facade

| Topic | Status | Import |
| --- | --- | --- |
| [`root`](root.md) | Implemented | `github.com/adhitiad/gotorch` |

## Packages

| Topic | Status | Import |
| --- | --- | --- |
| [`adapterproto`](adapterproto.md) | Experimental | `github.com/adhitiad/gotorch/src/adapterproto` |
| [`accelerator`](accelerator.md) | Experimental | `github.com/adhitiad/gotorch/src/accelerator` |
| [`audit`](audit.md) | Experimental | `github.com/adhitiad/gotorch/src/audit` |
| [`autograd`](autograd.md) | Implemented | github.com/adhitiad/gotorch/src/autograd |
| [audio](audio.md) | Implemented | `github.com/adhitiad/gotorch/src/audio` |
| [`authz`](authz.md) | Experimental | `github.com/adhitiad/gotorch/src/authz` |
| [`cabi`](cabi.md) | Experimental | `github.com/adhitiad/gotorch/src/cabi` |
| [`cli`](cli.md) | Implemented | `github.com/adhitiad/gotorch/src/cli` |
| [`compiler`](compiler.md) | Implemented | `github.com/adhitiad/gotorch/src/compiler` |
| [`compute`](compute.md) | Implemented | `github.com/adhitiad/gotorch/src/compute` |
| [`credential`](credential.md) | Experimental | `github.com/adhitiad/gotorch/src/credential` |
| [`data`](data.md) | Implemented | `github.com/adhitiad/gotorch/src/data` |
| [`device`](device.md) | Implemented | `github.com/adhitiad/gotorch/src/device` |
| [`distributed`](distributed.md) | Implemented | `github.com/adhitiad/gotorch/src/distributed` |
| [`dtype`](dtype.md) | Implemented | `github.com/adhitiad/gotorch/src/dtype` |
| [`errs`](errs.md) | Implemented | `github.com/adhitiad/gotorch/src/errs` |
| [`extension`](extension.md) | Implemented | `github.com/adhitiad/gotorch/src/extension` |
| [`fleet`](fleet.md) | Experimental | `github.com/adhitiad/gotorch/src/fleet` |
| [`generation`](generation.md) | Implemented | `github.com/adhitiad/gotorch/src/generation` |
| [`gateway`](gateway.md) | Implemented | `github.com/adhitiad/gotorch/src/gateway` |
| [gpu](gpu.md) | Experimental | `github.com/adhitiad/gotorch/src/gpu` |
| [`hub`](hub.md) | Experimental | `github.com/adhitiad/gotorch/src/hub` |
| [`identity`](identity.md) | Experimental | `github.com/adhitiad/gotorch/src/identity` |
| [`inference`](inference.md) | Implemented | `github.com/adhitiad/gotorch/src/inference` |
| [`inspect`](inspect.md) | Implemented | `github.com/adhitiad/gotorch/src/inspect` |
| [`interop`](interop.md) | Implemented | `github.com/adhitiad/gotorch/src/interop` |
| [`linalg`](linalg.md) | Implemented | `github.com/adhitiad/gotorch/src/linalg` |
| [`machine`](machine.md) | Implemented | `github.com/adhitiad/gotorch/src/machine` |
| [`memory`](memory.md) | Implemented | github.com/adhitiad/gotorch/src/memory |
| [`metering`](metering.md) | Experimental | `github.com/adhitiad/gotorch/src/metering` |
| [multimodal](multimodal.md) | Implemented | `github.com/adhitiad/gotorch/src/multimodal` |
| [`nn`](nn.md) | Implemented | `github.com/adhitiad/gotorch/src/nn` |
| [`nncompile`](nncompile.md) | Implemented | `github.com/adhitiad/gotorch/src/nncompile` |
| [`observability`](observability.md) | Implemented | `github.com/adhitiad/gotorch/src/observability` |
| [`optim`](optim.md) | Implemented | `github.com/adhitiad/gotorch/src/optim` |
| [`peft`](peft.md) | Implemented | `github.com/adhitiad/gotorch/src/peft` |
| [`platform`](platform.md) | Implemented | `github.com/adhitiad/gotorch/src/platform` |
| [`polyglot`](polyglot.md) | Experimental | `github.com/adhitiad/gotorch/src/polyglot` |
| [`profiler`](profiler.md) | Implemented | `github.com/adhitiad/gotorch/src/profiler` |
| [`quota`](quota.md) | Experimental | `github.com/adhitiad/gotorch/src/quota` |
| [`quantization`](quantization.md) | Implemented | `github.com/adhitiad/gotorch/src/quantization` |
| [`ragged`](ragged.md) | Partial | `github.com/adhitiad/gotorch/src/ragged` |
| [`registry`](registry.md) | Implemented | `github.com/adhitiad/gotorch/src/registry` |
| [`rng`](rng.md) | Implemented | `github.com/adhitiad/gotorch/src/rng` |
| [`runtime`](runtime.md) | Implemented | `github.com/adhitiad/gotorch/src/runtime` |
| [`scheduler`](scheduler.md) | Implemented | `github.com/adhitiad/gotorch/src/scheduler` |
| [`shape`](shape.md) | Implemented | `github.com/adhitiad/gotorch/src/shape` |
| [`sparse`](sparse.md) | Partial | `github.com/adhitiad/gotorch/src/sparse` |
| [`storage`](storage.md) | Implemented | `github.com/adhitiad/gotorch/src/storage` |
| [`tensor`](tensor.md) | Implemented | `github.com/adhitiad/gotorch/src/tensor` |
| [`training`](training.md) | Implemented | `github.com/adhitiad/gotorch/src/training` |
| [`tpu`](tpu.md) | Experimental | `github.com/adhitiad/gotorch/src/tpu` |
| [`npu`](npu.md) | Experimental | `github.com/adhitiad/gotorch/src/npu` |
| [`transformer`](transformer.md) | Implemented | github.com/adhitiad/gotorch/src/transformer |
| [vision](vision.md) | Implemented | `github.com/adhitiad/gotorch/src/vision` |
| [`workflow`](workflow.md) | Implemented | `github.com/adhitiad/gotorch/src/workflow` |
| [`rag`](rag.md) | Implemented | `github.com/adhitiad/gotorch/src/rag` |

## Executables

| Topic | Status | Command |
| --- | --- | --- |
| [`dpo`](cmd-dpo.md) | Implemented | `go run ./cmd/dpo` |
| [`examples`](cmd-examples.md) | Implemented | `go run ./cmd/examples` |
| [`gguf`](cmd-gguf.md) | Implemented | `go run ./cmd/gguf` |
| [`gateway`](cmd-gateway.md) | Implemented | `go run ./cmd/gateway` |
| [`fleetctl`](cmd-fleetctl.md) | Implemented | `go run ./cmd/fleetctl` |
| [`gotorch`](cmd-gotorch.md) | Implemented | `go run ./cmd/gotorch` |
| [`inference`](cmd-inference.md) | Implemented | `go run ./cmd/inference` |
| [`lora`](cmd-lora.md) | Implemented | `go run ./cmd/lora` |
| [`sft`](cmd-sft.md) | Implemented | `go run ./cmd/sft` |
| [`gotorch-mcp`](cmd-gotorch-mcp.md) | Implemented | `go run ./cmd/gotorch-mcp` |
| [`gotorch-cabi`](cmd-gotorch-cabi.md) | Experimental | `go build -tags gotorch_cabi -buildmode=c-shared ./cmd/gotorch-cabi` |

## Other languages

- Bahasa Indonesia (current)
- [English](../en/README.md)
- [Japanese](../jp/README.md)
- [Chinese](../zh/README.md)

## Notes

Before 1.0, APIs may change. Examples that are not available are not presented as current contracts. See the [public documentation index](../../README.md).





