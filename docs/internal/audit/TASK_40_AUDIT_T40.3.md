# TASK_40 — T40.3 TensorFlow, Flax/JAX and MLX Migration Review

> **Status:** Complete — one pinned external converter per framework,
> a shared strict Go record contract, and independently verifiable
> golden fixtures. Performed 2026-12-12 on the Windows AMD64 /
> CPython 3.14.5 reference host.
> **Scope:** checkpoint-to-SafeTensors migration only. Graph/model
> exchange is TASK_42; model parity is TASK_43.

## 1. Selected versions, schemas, and licensing

| Framework | Converter dir | Pinned runtime | Source dialect (verified by structure) | License basis |
|---|---|---|---|---|
| TensorFlow | `tools/tensorflow-checkpoint-converter/` | tensorflow 2.22.0 (same pin as the TASK_37 harness), safetensors 0.7.0, numpy 2.5.5, ml_dtypes 0.7.0 | TF V2 checkpoint bundle (`.index` + `.data-*`), read data-only via `tf.train.load_checkpoint` | tensorflow Apache-2.0; safetensors Apache-2.0; numpy BSD-3-Clause; ml_dtypes Apache-2.0 (installed LICENSE) |
| JAX/Flax/Orbax | `tools/jax-checkpoint-converter/` | jax 0.12.1, orbax-checkpoint 0.12.13, flax 0.12.12 (fixture construction), safetensors 0.7.0, numpy 2.5.5, ml_dtypes 0.7.0 | Orbax standard checkpoint directory (tensorstore/OCDBT), restored data-only; `params` subtree required | jax/flax/orbax Apache-2.0; safetensors Apache-2.0; numpy BSD-3-Clause; ml_dtypes Apache-2.0 |
| MLX | `tools/mlx-checkpoint-converter/` | safetensors 0.7.0, numpy 2.4.6 (data-only; see §3) | MLX SafeTensors weights file + optional sibling `config.json` | safetensors Apache-2.0; numpy BSD-3-Clause; converter glue MIT |

Licenses were read from installed distribution metadata on the
reference host (2026-12-12), not assumed. All dependencies are
runtime-only local installs in gitignored venvs; nothing is vendored
into the Go module.

Recorded per-conversion digests (regenerated golden records):

| Fixture | converter.sha256 | dependency_lock_sha256 | source files |
|---|---|---|---|
| tensorflow | `sha256:ea99cdb1e068e6c3d3fe2f2f49fffe924aadd5ccc21ad8234cb259c618c57b1d` | `sha256:431a0e85fcc30dc6a61b09fb430361f6104c7f317144260b30f8c87f29591133` | 3 |
| jax | `sha256:8c847815fcbfdd1a5de6610cb8bee988a3a8efd9e13b74797a606b0318e0aaf7` | `sha256:3876f25af009fd2f4a4fdb76d98a3939663b88b49c8a2c612299189e1e1ad72b` | 10 |
| mlx | `sha256:68f048055bf1d437524f7ae5fae71c33e96171c2959ae81954464e1e21a0121b` | `sha256:1e5f27605d64e204b4040e8ea1d7ec185b6255fedb265d43e2d09efa4fd1e1f0` | 2 |

## 2. Non-executable preference, name mapping, and layout

Every dialect above is read as arrays only: TF checkpoint tensors via
the bundle reader (no graph execution), Orbax arrays via the standard
restore (pickle-based `flax.serialization` is explicitly rejected),
MLX weights via the SafeTensors data format. Extension or directory
names are never format evidence; the dialect is recorded in the strict
Go record and cross-checked against the declared framework.

Name mapping is recorded per renamed tensor in `name_mappings`
(validated in Go against the canonical tensor manifest):

- TensorFlow: strip `/.ATTRIBUTES/VARIABLE_VALUE`, then `/` → `.`.
  `_CHECKPOINTABLE_OBJECT_GRAPH` → skipped `non_tensor_leaf`;
  `save_counter` → skipped `training_metadata`; optimizer slot
  variables (segment `Adam`/`SGD`/…) → skipped `optimizer_state`.
- JAX/Flax: export the `params` subtree only; strip the `params/`
  prefix, then `/` → `.`. Other top-level keys besides recognized
  training metadata reject the conversion.
- MLX: verbatim. Invalid canonical names reject.

Layout conversion is uniformly `contiguous_copy_v1`: each array is
materialized as one contiguous little-endian raw payload. Source
layout/strides are not carried into SafeTensors, which is the
documented conversion semantics — consumers must not infer source
memory layout from the output.

## 3. MLX limitation (explicit, not hidden)

`mlx==0.32.5` ships cp314/win_amd64 wheels, but on this host the
installed wheel contains only `core.cp314-win_amd64.pyd` with no
loadable backend: `import mlx.core` fails with a DLL load error even
though the VC++ runtime is present. The MLX converter therefore pins
only the data-format libraries, records `framework_runtime=false`
(allowed by the Go validator only for MLX), and takes the producer
version from `--producer-version` or the package config
`mlx_version` — never guessed. Consequences, all documented in the
tool README:

- The MLX golden fixture package is written with the pinned
  safetensors library using MLX naming and synthetic constants (the
  polyglot-fixture precedent). It is **not** claimed to be generated
  by the MLX runtime.
- Tied-weight alias detection is not claimed for this dialect.
- `bfloat16` MLX packages reject in v1 (no `ml_dtypes` in the pinned
  data-only environment) with a typed diagnostic.

If a loadable MLX runtime becomes available on a reference host, the
same record schema supports `framework_runtime=true` with an `mlx`
dependency pin; no contract change would be needed.

## 4. Determinism notes per framework

- TensorFlow V2 checkpoint bytes are deterministic for the pinned
  toolchain (verified by double-save hashing), so the whole fixture
  regenerates byte-identically.
- Orbax checkpoint directories are **not** byte-stable across saves
  (random OCDBT object ids in file names). Conversion of a fixed
  source is byte-deterministic (tested); each generated source
  instance is pinned with its record, and regeneration re-pins both.
  Payload values remain locked by the Go test independent of source
  instance ids.
- MLX fixture bytes are deterministic (safetensors writer + sorted
  JSON config).

## 5. Evidence

- Go: `TestT403GoldenFrameworkCheckpointsMatchPinnedValues` verifies
  all three records end to end (source re-hash of every declared file,
  SafeTensors parse, per-tensor payload SHA-256 pinned values,
  mappings, skipped keys) with no framework runtime present;
  `TestT403FrameworkRecord*` covers unsafe-record rejection including
  dialect/framework mismatch, runtime-pin rules, identity/duplicate
  mappings, and source-path escape.
- Python: per-tool unittest suites (TensorFlow 5, JAX 6, MLX 6 tests)
  cover mapping/skipped semantics, rejection paths, runtime-budget
  enforcement, and byte determinism on fixed sources. One real defect
  was found and fixed during T40.3: producer-version validation in
  all three converters now runs before any output is written, so a
  rejected conversion leaves no artifact behind.
- Framework libraries stay outside core: no Go file imports or
  references a TF/JAX/MLX runtime; converters are operator-invoked
  CLIs in gitignored venvs under `tools/`, exactly as for PyTorch.

## 6. Verdict

T40.3 acceptance is met with one documented asymmetry: the MLX
adapter is a data-only SafeTensors-package adapter (its native
interchange format) rather than an MLX-runtime conversion, and its
fixture is synthetic-by-construction. TensorFlow and JAX/Flax/Orbax
adapters run their pinned native runtimes and carry runtime-generated
fixtures. Model parity is not claimed for any framework; that remains
the TASK_43 gate.

## 7. Addendum (2026-12-12): probe-level model parity evidence

After the original verdict above, TASK_40's Definition of Done item on
independent Tensor/architecture/model parity evidence was closed at
probe level:

- Each converter directory gained a `parity_probe.py` reference script
  that loads the **source** checkpoint with its pinned framework
  runtime (PyTorch `weights_only` load; TensorFlow data-only checkpoint
  reader; Orbax restore; MLX package arrays via NumPy float64 because
  the MLX runtime wheel cannot load on this host) and computes a small,
  exactly defined forward probe in float64:
  - PyTorch: gather embedding rows `[0,2]`, scale by norm, project with
    `q_proj`, apply tied `lm_head` → 8 logits.
  - TensorFlow: gather `[0,1]`, scale by norm, head projection plus
    `q_proj` on the first two columns → 8 values.
  - JAX/Flax: Dense, Flax-semantics LayerNorm (eps `1e-6`), then
    `q_proj` on the first two hidden units → 5 values.
  - MLX: gather `[1,3]`, scale by norm, project with `q_proj` → 6 values.
- `TestT40ParityProbesMatchSourceFrameworkReferences` recomputes the
  same probes in Go from the converted SafeTensors payloads (decoded
  f32/f16/bf16/i64 → f64) after full record verification, and matches
  the pinned framework references within `1e-12` absolute+relative
  tolerance. All four subtests pass.
- Scope is deliberate: this evidences that converted tensors drive the
  defined fixture computations identically across implementations. It
  is not full architecture realization, not parity on real checkpoints,
  and not an MLX-runtime comparison. Real-model L3–L5 promotion remains
  TASK_43 work, recorded in the TASK_43 handoff table.
