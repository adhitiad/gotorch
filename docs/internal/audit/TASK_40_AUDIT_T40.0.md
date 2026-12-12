# TASK_40 AUDIT — T40.0 Checkpoint threat model and producer inventory

> **Status:** Complete for T40.0.
> **Scope:** checkpoint provenance, binary classification, threat model, trust levels, and permitted import paths. T40.1–T40.5 implementation evidence lives in `TASK_40.md` and `MODEL_INTEROP.md`.
> **Target branch:** `main`.
> **Verification date:** 2026-12-12, Windows AMD64 reference host.

## 1. Method

Two evidence classes are kept separate:

1. **Measured on this host** — artifacts produced and inspected with the pinned toolchain below.
2. **Documented, not sampled here** — producers whose artifacts were not generated on this host. Their permitted import path is deliberately fail-closed: rejected as unsupported until T40.3 pins and samples them.

Measured toolchain (separate venv `tools/pytorch-checkpoint-converter/.venv`, never imported by the Go module):

- CPython 3.14.5 (Windows AMD64)
- `torch==2.12.0+cpu`
- `safetensors==0.7.0`
- `numpy==2.4.6`

Probe: `torch.save` of a plain state dict (new zip format and `_use_new_zipfile_serialization=False`), a `torch.nn.Module` instance, an optimizer-state dict, and a Lightning-shaped `.ckpt` dict. Each archive was opened with `zipfile` and `torch.load(..., weights_only=True)` was attempted.

## 2. Measured artifact structures

| Artifact (producer) | Container | Measured members / markers | Consequence for import |
|---|---|---|---|
| `state_dict.pt` (`torch.save(dict[str, Tensor])`, torch 2.12.0) | zip | `PK\x03\x04`; members `<stem>/data.pkl`, `<stem>/version`=`3\n`, `<stem>/.format_version`=`1`, `<stem>/.storage_alignment`=`64`, `<stem>/byteorder`=`little`, `<stem>/.data/serialization_id` (40 bytes), one `<stem>/data/N` per storage | Structured archive, but `data.pkl` is still executable pickle (contains `GLOBAL torch._utils._rebuild_tensor_v2` and `torch.FloatStorage`). Core must not parse it. |
| `state_dict_legacy.pt` (`_use_new_zipfile_serialization=False`) | raw pickle | Starts `80 02` (pickle protocol 2), no zip magic | Pure pickle stream. Rejected by suffix and by absence of a recognised non-executable container. |
| `full_model.pt` (`torch.save(nn.Module)`) | zip | Same archive layout; `data.pkl` references `__main__.TinyModel`, `torch.nn.modules.linear.Linear`, `__builtin__.set`, module hook dicts | Carries arbitrary class reconstruction. `weights_only=True` refuses it. Never a valid conversion input for GoTorch. |
| `with_optimizer.pt` (`{"model", "optimizer"}`) | zip | Same archive layout; contains optimizer `param_groups` and `state` | **`weights_only=True` loads it successfully.** `weights_only` is not a schema or trust boundary; optimizer objects must be rejected by an explicit schema check. |
| `lightning.ckpt` (Lightning-shaped dict) | zip | Same archive layout plus keys `state_dict`, `optimizer_states`, `epoch`, `global_step`, `hyper_parameters`, `pytorch-lightning_version` | The `.ckpt` suffix says nothing about the producer; the key schema does. Non-weight keys are skipped and reported, never converted. |

Minimum facts used for classification:

- Zip magic `50 4b 03 04` plus per-storage `data/N` members and a pickle `data.pkl` identifies the torch zip container family. The member prefix is the **file stem**, not a constant.
- Pickle protocol is declared by the leading `0x80` byte; legacy checkpoints are not zip archives.
- SafeTensors has no pickle: 8-byte little-endian header length followed by JSON, then raw payload.
- An extension (`.pt`, `.pth`, `.bin`, `.ckpt`) never identifies any of the above.

## 3. Producer and schema inventory

| Candidate | Named producer / version | Serialization class | Evidence status | Permitted import path |
|---|---|---|---|---|
| PyTorch `.pt` / `.pth` (zip) | `torch.save`, torch 2.12.0 measured; format version marker `1`, byteorder `little`, storage alignment `64` | Structured archive containing executable pickle | Measured | Trusted external conversion only (T40.2). Core rejects the source. |
| PyTorch legacy pickle `.pt` | `torch.save(..., _use_new_zipfile_serialization=False)`, protocol 2 measured | Executable serialization | Measured | Trusted external conversion only. Core rejects. |
| `pytorch_model.bin` | Hugging Face `save_pretrained` (torch backend) writes the same `torch.save` state dict | Structured archive containing executable pickle | Measured structure (identical container); producer package not installed here | Conversion workflow only; never suffix-based loading. |
| Lightning `.ckpt` | Lightning-style dict measured; producer package not installed here | Structured archive + producer-specific key schema | Measured shape, producer version unverified | Convert only after a known key schema is recorded in the conversion report; unknown key schemas are rejected. |
| DeepSpeed / ZeRO sharded state | `torch.save` per-rank dicts plus a shard index | Structured archive containing executable pickle | Not sampled | Rejected until sampled and pinned (no shard merge claimed). |
| TensorFlow checkpoint v1/v2 | `tf.train.Checkpoint` (`.index`, `.data-*-of-*`, `checkpoint`) | Protobuf-structured, non-executable binary tables | Not sampled (TensorFlow not installed here) | Rejected until T40.3 pins an exporter + fixture. A separately audited non-executable reader is the only alternative. |
| TensorFlow SavedModel | `model.save` (`saved_model.pb` + variables) | Protobuf graph + variables | Not sampled | Graph/exchange scope; rejected by TASK_40. |
| Flax / JAX / Orbax | Orbax `StandardCheckpointHandler` (directory of msgpack/zarr-like arrays) | Structured arrays, non-executable | Not sampled | Rejected until T40.3 pins exact schema and array types. |
| MLX artifacts | `mlx.core.save` (`.safetensors`) and `mx.savez` (`.npz`) | SafeTensors/NPZ containers | Not sampled; MLX runtime is Apple-silicon only and cannot be verified on this host | SafeTensors/NPZ enter only through the existing TASK_39 adapters with an explicit override; MLX-specific layout claims are rejected. |
| Raw `.tensor` / `.bin` payload | Unknown producer | Unstructured bytes | N/A | Only with a schema-1 raw manifest (TASK_39). |

Classification buckets used by the contract: **safe tensor container** (SafeTensors, NPY, NPZ, raw-with-manifest), **structured archive** (torch zip, TF/Orbax checkpoint directories), **graph package** (ONNX, SavedModel), **executable serialization** (pickle streams, model objects, optimizer objects).

## 4. Threat model

| Threat | Mechanism | Control |
|---|---|---|
| Arbitrary code execution on import | Pickle `GLOBAL`/`REDUCE` reconstruction; model and optimizer objects; custom classes | Go core never deserializes pickle. `TestCompatibilityAuditNoPickleUnpickleInCore` plus `CheckWeightSourceSupported` extension rejection. Conversion runs only as operator-invoked external tooling. |
| False safety assumption from `weights_only` | Measured: an optimizer-state checkpoint loads fine with `weights_only=True` | Converter rejects non-tensor leaves and non-weight keys **by schema**, and the contract records skipped/unsupported keys. `weights_only` is defence-in-depth only, never called a sandbox. |
| Resource exhaustion | Zip bombs, huge storage members, extreme tensor counts/shapes, deep metadata | Core: bounded SafeTensors/TASK_38 contract limits plus conversion-record budgets enforced on output (size, tensor count, per-tensor bytes). Converter: source/output byte budgets, file-count and runtime budgets. |
| Path traversal / archive escape | Zip member names containing `../`, absolute paths, or a second directory level | Converter rejects non-plain member names; Go reads only the declared output file. |
| Integrity misrepresentation | Digest treated as authentication; converter declares its own output digest | Digest is corruption detection only. Core recomputes the output SHA-256 and byte range/tensor metadata rather than trusting the record. Provenance is declarative, not signed. |
| Ambiguous suffix spoofing | A pickle payload renamed `.safetensors`, or a `.ckpt` from an unrelated producer | Content-first detection (TASK_38) and schema-declared source format; unknown dialects rejected. |
| Converter supply chain | Unpinned converter, floating PyTorch version, typosquatted package, missing license | Converter name/version/SHA-256/license and pinned PyTorch version are required for external conversion; dependency pin file and recorded transcript. |
| Secret / payload leakage | Checkpoint paths, metadata, tensor values in logs | Record fields reject control characters; diagnostics stay structural; no tensor payload is logged. |
| Trust laundering | "Separate process" described as isolation, or untrusted input treated as trusted | Contract requires an explicit trust level; `untrusted` is rejected; documentation states process separation is not an OS sandbox. |

## 5. Trust levels

| Level | Meaning | Permitted |
|---|---|---|
| `trusted_local` | Operator controls the source artifact and runs conversion in their own environment | Yes, with acknowledgement |
| `trusted_isolated` | Operator runs conversion in a separately managed environment with no credentials or network access to production | Yes, with acknowledgement |
| `untrusted` | Source provenance unknown, or received from an untrusted channel | **No.** Rejected by the contract; no conversion path. |

`trusted_isolated` is an operator assertion about their environment. It is not verified by GoTorch, and it does not convert process separation into an OS sandbox.

## 6. Rules reconfirmed

- **TASK_11 no-pickle rule:** core has no pickle/unpickle path; the guard test remains the enforcement point. `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, `.ckpt` are rejected by `CheckWeightSourceSupported`.
- **TASK_24 external-tool boundary:** external Python tooling is authoring/conversion only; no Python at GoTorch model runtime; no embedded interpreter or LibTorch binding; artifacts are validated as pure data.
- **TASK_38/39:** converted output must be a declared format opened through the bounded adapters; detection is content-first; a suffix alone never selects a parser.
- **TASK_43:** matching tensor keys/shapes/dtypes/values is L2 evidence. Model assembly, inference, and parity stay separate gates.

## 7. Consequences for T40.1–T40.5

- T40.1 must not put conversion parameters or skipped keys inside `ArtifactManifest`/`CanonicalTensorManifest` (both are strict schemas). A separate strict conversion record references both manifests by digest.
- T40.2 must reject optimizer objects by schema and report them, because `weights_only` demonstrably accepts them.
- T40.3 stays fail-closed for TensorFlow, JAX/Flax/Orbax and MLX until each producer is sampled and pinned; no adapter is claimed from published documentation alone.
- T40.4 must record converter digest/license and enforce output-side budgets in Go, since the runtime budget of the external process cannot be enforced by core.
- T40.5 must publish per-producer status, never a blanket `.pt`/`.pth`/`.bin`/`.ckpt` support claim.
