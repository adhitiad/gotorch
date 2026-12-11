# Direct Go model loading and conversion workflows

## Scope

This page documents the Go-native path for exchanging model artifacts. The path uses `src/interop` for formats and compatibility metadata, `src/data` for tokenizer assets, `src/tensor` for tensor values, and `src/nn` for named state. No Python export script, external converter, CGo binding or vendor SDK is required for any workflow below.

A workflow ends at validated metadata, named tensors, a constructed decoder-only model, a graph description, a serialized artifact, or a reloadable model bundle. It does not execute arbitrary models, bind arbitrary parameter names to constructors, or prove numerical equality with another framework. Support is reported per architecture/config, tokenizer assets, weight layout, dtype and declared operator at a declared opset. See [Model Interoperability](MODEL_INTEROP.md) for the source-of-truth registries.

## Rules for every workflow

1. Treat every external file as untrusted. Use `Default...Limits` or stricter values; a breach returns `*interop.ResourceLimitError` and `interop.IsResourceLimit` reports it.
2. Pass a non-nil `context.Context` to `LoadSafetensorsWeights`. Cancellation is checked between shards and tensors.
3. Close owned values. `ONNXModel.Close`, `tensor.Tensor.Close`, `nn.StateDict.Close` and the `nn.StateDict` returned by `NativeFile.StateDict` release owned tensors. `SafetensorsFile` has no `Close`, but tensors returned by its `Tensor` method do. `training.Checkpoint` follows its own lifecycle.
4. Do not infer architecture, dtype or tokenizer behavior from a file name or tensor name. Read and validate metadata first.
5. Do not promote an `experimental` mapping to `supported` because one file parsed. Promotion requires registry, manifest, fixture and document changes in the same commit.

The examples are runnable as `Example` tests in `src/interop/workflow_example_test.go`.

## 1. Gate a snapshot with its manifest

`compatibility.manifest.json` is a declarative contract, not a runner. `ReadModelCompatibilityManifestFile` already calls `Validate`, which resolves the architecture, dtype and operator entries against the global registries and rejects duplicate/unknown fields, bad versions, trailing JSON, status promotion and unsorted arrays. Verify fixtures before trusting a parity flag.

```go
dir := "/models/llama-local"
manifest, err := interop.ReadModelCompatibilityManifestFile(
 filepath.Join(dir, interop.ManifestFileName),
 interop.DefaultManifestLimits(),
)
if err != nil {
 return err
}
if err := interop.VerifyManifestFixtures(manifest, dir, interop.DefaultManifestLimits()); err != nil {
 return err
}
if manifest.Status == interop.StatusPlanned || manifest.Status == interop.StatusUnsupported {
 return fmt.Errorf("manifest status %s is not loadable", manifest.Status)
}
```
`VerifyManifestFixtures` requires each `true` parity dimension to have a fixture and rejects a fixture on a `false` dimension. Digest mismatch returns `interop.ErrIntegrityMismatch`. Current registries are `experimental`, so a passing manifest does not change the status. `Clone`, `OperationNames` and `FixturePaths` return copies.

## 2. Resolve config, generation metadata and tokenizer assets

`ReadHuggingFaceConfigFile` parses the closed `config.json` subset. `generation_config.json` is optional. `ResolveHuggingFacePlan` maps validated metadata to dimensions and identifiers for existing `src/transformer` primitives; it does not build those primitives.

```go
cfg, err := interop.ReadHuggingFaceConfigFile(
 filepath.Join(dir, interop.HuggingFaceConfigFileName),
 interop.DefaultHuggingFaceLimits(),
)
if err != nil {
 return err
}

var generation *interop.HuggingFaceGenerationMetadata
genPath := filepath.Join(dir, interop.HuggingFaceGenerationFileName)
if _, err := os.Stat(genPath); err == nil {
 generation, err = interop.ReadHuggingFaceGenerationFile(genPath, interop.DefaultHuggingFaceLimits())
 if err != nil {
 return err
 }
} else if !errors.Is(err, os.ErrNotExist) {
 return err
}

plan, err := interop.ResolveHuggingFacePlan(cfg, generation)
if err != nil {
 return err
}
```
Only `llama`, `mistral` and `qwen2` with their accepted classes pass validation. `bert` and `gpt2` are `planned` and fail with `errs.ErrUnsupportedOperation`. `torch_dtype: "auto"` is unsupported. `plan.DType` is the dtype to require from weights; `plan.StopCondition` uses EOS and `max_new_tokens` without claiming a generation runner.

Tokenizer assets are loaded separately. `data.FromDirectory` reads the known HF-compatible filenames and ignores missing ones; a missing vocabulary leaves an empty config, not an error.

```go
tokenizer, err := data.FromDirectory(dir)
if err != nil {
 return err
}
bos := tokenizer.SpecialTokenID("bos_token") // -1 when the asset is absent
_ = bos
```
Loading tokenizer assets proves format-level parity only. It does not bind the vocabulary to a model or implement external tokenizer semantics.

## 3. Load sharded weights into a state dictionary

Read the index, choose explicit source names and translate them with a pure deterministic mapper. `nil` mapper means identity; that is only correct when source names already match the target state names.

```go
index, err := interop.ReadSafetensorsIndexFile(
 filepath.Join(dir, interop.SafetensorsIndexFileName),
 interop.DefaultSafetensorsIndexLimits(),
)
if err != nil {
 return err
}

targets := map[string]string{
 "model.embed_tokens.weight": "embed_tokens.weight",
}
mapper := interop.SafetensorsWeightMapFunc(func(source string) (string, bool) {
 target, ok := targets[source]
 return target, ok
})

state, diagnostics, err := interop.LoadSafetensorsWeights(ctx, dir, index,
 interop.SafetensorsLoadOptions{
 Expected: []string{"model.embed_tokens.weight"},
 Mapper: mapper,
 Strict: true,
 ExpectedDType: plan.DType,
 },
 interop.DefaultSafetensorsLoadLimits(),
)
if err != nil {
 return err
}
defer state.Close()
_ = diagnostics // empty when Strict is true
```
The loader processes shards and names in sorted order, one shard at a time. It checks the index `total_size` before opening shards and rejects unsafe shard basenames. `Strict: true` turns missing, unexpected, unmapped or duplicate keys into `*interop.WeightKeyError`; without strict mode the same facts are returned as sorted diagnostics. The result is a named tensor set, not a model. `nn.LoadStateDict` remains available when a module already exists and its parameter names match the state.

For a single file, `ReadSafetensorsFile(path, interop.DefaultSafetensorsLimits)` exposes `Names`, `Metadata`, `Bytes` and `Tensor`. The sharded writer is not part of this slice: `WriteSafetensorsFile` emits one deterministic file.

## 4. Build and round-trip a decoder-only model bundle

For the declared `llama`/`mistral`/`qwen2` layout, a validated plan and a checkpoint directory become a constructed model instead of a named tensor set. `BuildAndLoadDecoderOnlyModelFromDirectory(ctx, plan, dir, opts)` resolves the single-file or sharded layout from headers only, runs the materialization preflight, constructs the model and strict-loads every parameter; missing, unexpected, unmapped or shape-mismatched tensors fail the whole build and return no model. `BuildAndLoadDecoderOnlyModel(ctx, plan, dir, index, opts)` is the same builder over an index you resolved yourself. Loaded parameters are owning copies, so the checkpoint files may be closed or deleted after a successful build.

`ExportDecoderOnlyModel(plan, model, dir, opts)` writes a reloadable bundle: regenerated `config.json`, `generation_config.json`, `model.safetensors` under Hugging Face keys, requested tokenizer assets and `model-manifest.json`. `LoadModelBundle(ctx, dir, injectOpts)` re-parses the manifest and config, rebuilds the shard index from the manifest, strict-loads the weights and re-injects a LoRA adapter when the bundle contains one. Mixed parameter dtypes and quantized projectors are rejected because the bundle stores dense weights. Round-trip parity is verified with synthetic checkpoints written by GoTorch's own writer; no downloaded checkpoint or Python step is involved. Other architecture families remain metadata mappings and claim no model construction or weight binding.

## 5. Convert Go tensors through Safetensors and native containers

Go tensors can be written and read without an export script. The native wrapper adds version and integrity metadata around the existing `nn.StateDict` binary format.

```go
value, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
if err != nil {
 return err
}
defer value.Close()

state := nn.NewStateDict()
defer state.Close()
if err := state.Put("layer.0.weight", value); err != nil { // Put copies the tensor
 return err
}

if err := interop.WriteSafetensorsFile("model.safetensors",
 []interop.SafetensorsWriteEntry{{Name: "layer.0.weight", Tensor: value}},
 nil,
 interop.DefaultSafetensorsLimits(),
); err != nil {
 return err
}

if err := interop.WriteNativeStateFile("state.gotmodel", state,
 map[string]string{"source": "go"}, interop.DefaultNativeLimits()); err != nil {
 return err
}

native, err := interop.ReadNativeFile("state.gotmodel", interop.DefaultNativeLimits())
if err != nil {
 return err
}
restored, err := native.StateDict()
if err != nil {
 return err
}
defer restored.Close()
```
`ReadNativeFile` verifies the header and payload SHA-256 digests before returning a payload. A mismatch returns `interop.ErrIntegrityMismatch`; the digest detects corruption and is not authentication. Check `native.Kind` and `native.PayloadVersion` when reading foreign files. `training.Checkpoint` uses `WriteNativeCheckpointFile` and `NativeFile.Checkpoint` with the same container.

## 6. Build and exchange an ONNX graph in Go

`NewONNXModel` builds a graph from an explicit IR version and default-domain opset. `AddNode` validates the operator, opset and dtype against the matrix; the value and initializer mutators validate names, shapes and dtypes. `ExportONNX` writes the same bytes as `MarshalONNX`; `ImportONNX` and `ParseONNX` validate them back into a graph description.

```go
model, err := interop.NewONNXModel(10, 13, "go_graph")
if err != nil {
 return err
}
defer model.Close()

if err := model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 return err
}
if err := model.AddInput(interop.ONNXValueInfo{Name: "w", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 return err
}
if err := model.AddNode(interop.ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
 return err
}
if err := model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 return err
}
if err := interop.ExportONNX("graph.onnx", model); err != nil {
 return err
}

imported, err := interop.ImportONNX("graph.onnx", interop.DefaultONNXLimits())
if err != nil {
 return err
}
defer imported.Close()
nodes := imported.NodesCopy() // mapped GoTorchOp and experimental status
```
This is graph serialization, not model execution or arbitrary PyTorch conversion. Intermediate value info is propagated through node outputs during validation; `AddValueInfo` is available when an explicit declaration is needed. Float16 and bfloat16 initializers keep raw bits in `raw_data`; operator dtypes remain float32 and float64.

## Explicitly unsupported inputs

The list is closed. An item is not supported because another package happens to have a related local operation.

| Input | Result |
|---|---|
| HF `bert` with `BertModel`, `gpt2` with `GPT2Model` or `GPT2LMHeadModel` | `planned`; parsing target validation fails with `errs.ErrUnsupportedOperation` |
| Any other HF `model_type` or class | No registry entry; `LookupHuggingFaceArchitecture` returns false and validation fails |
| HF `torch_dtype: "auto"` or unknown dtype token | Rejected; no dtype is inferred from file or tensor names |
| `pytorch_model.bin`, `*.pt`, `*.ckpt` or other pickle archives | No `src/interop` reader exists; do not route these bytes to Safetensors or ONNX parsers |
| A weight file without validated config and manifest | Weights only; no architecture, tokenizer, generation or inference claim |
| ONNX `If`, `Loop`, `Scan`, custom domains, string/quantization/random/dynamic-shape ops | `errs.ErrUnsupportedOperation` from importer and exporter |
| Graph default opset outside `7..22` or IR outside `7..10` | `errs.ErrUnsupportedSerializationVersion` |
| Unknown operator or node below its declared `MinOpset` | `errs.ErrUnsupportedOperation` |
| Batched `MatMul`, non-2D `Conv`/pooling, arbitrary-axis `Concat`, `Gemm transA=true`, `Reshape allowzero=true`, `AveragePool count_include_pad=true`, non-`none` `Gelu approximate`, reductions without constant `axes` | `errs.ErrUnsupportedOperation` |
| ONNX operator dtype other than float32/float64, including complex, string and float8 | `errs.ErrUnsupportedDType`; initializers may still preserve accepted serialized dtypes |
| Safetensors `F8_E4M3` / `F8_E5M2`, native `complex64` / `complex128` | `errs.ErrUnsupportedDType` |
| Tokenizer filenames outside the known `src/data` set, or tokenizer/model binding | Asset is ignored by `data.FromDirectory`; binding is not implemented |

No workflow depends on a Python export step. A Python-produced file is accepted only when its bytes fit one of the formats and subsets above.

## Error handling

Use `errors.Is`/`errors.As` with the same mapping as the rest of the API: `errs.ErrUnsupportedOperation`, `errs.ErrUnsupportedDType`, `errs.ErrUnsupportedSerializationVersion`, `errs.ErrInvalidSerialization`, `errs.ErrInvalidArgument`, `interop.IsResourceLimit`, `interop.WeightKeyError` and `interop.ErrIntegrityMismatch`. Do not recover from these by guessing a dtype, rewriting a graph or widening a limit silently.
