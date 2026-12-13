# Interop fixture corpus (TASK_43 T43.1)

Generated from `InteropFixtureCorpus()`; do not edit by hand.

The corpus pins license-reviewed artifacts used as evidence for the
TASK_43 compatibility matrix. A fixture existing here never raises a
support level by itself: `interop/` adapters must still pass the
expectation recorded below.

Regenerate bytes, digests and this table only when a fixture truly changes:

```sh
GOTORCH_UPDATE_FIXTURE_CORPUS=1 go test ./src/interop -run TestWriteInteropFixtureCorpus -count=1
```

Regular CI never sets that variable and never downloads artifacts. It only
reads committed bytes, verifies every SHA-256 and runs the registered
adapters against the recorded entry file.

Committed to the repository: **34 fixtures, 7 kinds, 46259 bytes**.
Download-only pins (never vendored): **4 artifacts, 2741826940 bytes**.

## Committed fixtures

| ID | Format | Kind | Expectation | Producer | Version | License | Source revision | Entry | Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `ambiguous/opaque-container` | npz | ambiguous | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/ambiguous/opaque-container.zip` | 140 |
| `gguf/huge-tensor-count` | gguf | oversized | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/gguf/huge-tensor-count.gguf` | 272 |
| `gguf/tiny-v3` | gguf | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/gguf/tiny-v3.gguf` | 272 |
| `gguf/truncated` | gguf | truncated | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/gguf/truncated.gguf` | 264 |
| `gguf/unsupported-version` | gguf | unsupported | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/gguf/unsupported-version.gguf` | 264 |
| `migrations/jax-orbax-checkpoint` | safetensors | valid | accepted | jax | 0.12.1 | Apache-2.0 | `synthetic:jax:tiny-jax-flax:13a33ef0dfa7` | `src/interop/testdata/jax-checkpoint/model.safetensors` | 11254 |
| `migrations/mlx-package` | safetensors | valid | accepted | mlx | 0.32.5 | Apache-2.0 | `synthetic:mlx:tiny-mlx:793e93a24bd8` | `src/interop/testdata/mlx-checkpoint/model.safetensors` | 5229 |
| `migrations/pytorch-lightning-checkpoint` | safetensors | valid | accepted | pytorch | 2.12.0+cpu | Apache-2.0 | `synthetic:pytorch:tiny-training-checkpoint:ff256ddb88c7` | `src/interop/testdata/pytorch-checkpoint/lightning.safetensors` | 7057 |
| `migrations/pytorch-state-dict` | safetensors | valid | accepted | pytorch | 2.12.0+cpu | Apache-2.0 | `synthetic:pytorch:tiny-state-dict:3982ffccd440` | `src/interop/testdata/pytorch-checkpoint/state_dict.safetensors` | 7216 |
| `migrations/tensorflow-checkpoint` | safetensors | valid | accepted | tensorflow | 2.22.0 | Apache-2.0 | `synthetic:tensorflow:tiny-tensorflow:3ad57b1dc845` | `src/interop/testdata/tensorflow-checkpoint/model.safetensors` | 7346 |
| `native/digest-mismatch` | native | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/native/digest-mismatch.native` | 294 |
| `native/tiny-state` | native | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/native/tiny-state.native` | 294 |
| `npy/fortran-f32` | npy | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npy/fortran-f32.npy` | 144 |
| `npy/object-dtype` | npy | unsupported | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npy/object-dtype.npy` | 129 |
| `npy/shape-overflow` | npy | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npy/shape-overflow.npy` | 128 |
| `npy/tiny-f32-v1` | npy | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npy/tiny-f32-v1.npy` | 136 |
| `npy/tiny-f64-v2` | npy | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npy/tiny-f64-v2.npy` | 144 |
| `npz/lying-uncompressed-size` | npz | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npz/lying-uncompressed-size.npz` | 244 |
| `npz/non-npy-entry` | npz | unsupported | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npz/non-npy-entry.npz` | 146 |
| `npz/path-traversal-entry` | npz | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npz/path-traversal-entry.npz` | 272 |
| `npz/tiny-two-arrays` | npz | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/npz/tiny-two-arrays.npz` | 466 |
| `onnx/external-data` | onnx | unsupported | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/onnx/external-data.onnx` | 102 |
| `onnx/malformed` | onnx | malformed | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/onnx/malformed.onnx` | 6 |
| `onnx/tiny-add` | onnx | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/onnx/tiny-add.onnx` | 119 |
| `raw/bad-digest` | raw-manifest | adversarial | rejected-open | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/raw/bad-digest/manifest.json` | 573 |
| `raw/oversized-declaration` | raw-manifest | oversized | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/raw/oversized-declaration/manifest.json` | 589 |
| `raw/path-traversal` | raw-manifest | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/raw/path-traversal/manifest.json` | 581 |
| `raw/tiny` | raw-manifest | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/raw/tiny/manifest.json` | 1056 |
| `raw/unsupported-schema` | raw-manifest | unsupported | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/raw/unsupported-schema/manifest.json` | 565 |
| `safetensors/indexed-shards` | safetensors | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/safetensors/indexed/model-00001-of-00002.safetensors` | 423 |
| `safetensors/malformed-header` | safetensors | malformed | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/safetensors/malformed-header.safetensors` | 45 |
| `safetensors/overlapping-offsets` | safetensors | adversarial | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/safetensors/overlapping-offsets.safetensors` | 123 |
| `safetensors/single-f32` | safetensors | valid | accepted | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/safetensors/single-f32.safetensors` | 185 |
| `safetensors/truncated` | safetensors | truncated | rejected-inspect | gotorch-fixture-gen | 1 | MIT | `synthetic:gotorch-fixture-gen-1` | `src/interop/testdata/corpus/safetensors/truncated.safetensors` | 181 |

## Format coverage

| Format | Committed fixtures | Kinds |
| --- | ---: | --- |
| gguf | 4 | oversized, truncated, unsupported, valid |
| native | 2 | adversarial, valid |
| npy | 5 | adversarial, unsupported, valid |
| npz | 5 | adversarial, ambiguous, unsupported, valid |
| onnx | 3 | malformed, unsupported, valid |
| raw-manifest | 5 | adversarial, oversized, unsupported, valid |
| safetensors | 10 | adversarial, malformed, truncated, valid |

## Download-only pins

These large artifacts stay outside the repository. They are evidence only
after an operator downloads them to `GOTORCH_T41_FIXTURE_DIR` and the
TASK_41 pinned-fixture test verifies the same SHA-256.

| ID | Producer | Version | License | Source revision | File | Bytes | SHA-256 | URL |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| `download/qwen2.5-0.5b-instruct-awq` | Qwen (llm-awq export) | Qwen2.5-0.5B-Instruct-AWQ | Apache-2.0 | `db09cd27ead7fee40cdee309693cf83601b9c899` | `awq/model.safetensors` | 730652248 | `sha256:c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b` | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/resolve/db09cd27ead7fee40cdee309693cf83601b9c899/model.safetensors |
| `download/qwen2.5-0.5b-instruct-base` | Qwen | Qwen2.5-0.5B-Instruct | Apache-2.0 | `7ae557604adf67be50417f59c2c2f167def9a775` | `base/model.safetensors` | 988097824 | `sha256:fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors |
| `download/qwen2.5-0.5b-instruct-exl2` | cgus (ExLlamaV2 0.2.4 export) | Qwen2.5-0.5B-Instruct-exl2 | Apache-2.0 | `658760235749b52278d7dbc7523626b6dd32fc8c` | `exl2/output.safetensors` | 563693276 | `sha256:169b98d8f6c82690a2dd9b06789b2b802c466d81d820e3fce020b140e0f35207` | https://huggingface.co/cgus/Qwen2.5-0.5B-Instruct-exl2/resolve/658760235749b52278d7dbc7523626b6dd32fc8c/output.safetensors |
| `download/qwen2.5-0.5b-instruct-gptq-int4` | Qwen (AutoGPTQ export) | Qwen2.5-0.5B-Instruct-GPTQ-Int4 | Apache-2.0 | `c34a4a91629f09f73a285f32dbd26106b033c654` | `gptq/model.safetensors` | 459383592 | `sha256:44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a` | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/resolve/c34a4a91629f09f73a285f32dbd26106b033c654/model.safetensors |

Licenses are recorded per fixture. Generated fixtures are MIT (this
repository's license); converted and upstream artifacts carry the license
recorded by their conversion record or upstream model card.
