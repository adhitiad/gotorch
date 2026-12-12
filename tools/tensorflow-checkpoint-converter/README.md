# TensorFlow checkpoint converter (TASK_40 T40.3)

Operator-invoked, pinned external converter that turns a trusted
TensorFlow V2 checkpoint into one SafeTensors container plus a strict
`interop.FrameworkConversionRecord` (schema version 1). GoTorch core
never runs this tool and never opens a TensorFlow checkpoint.

## Boundary and dialect

- Input is a TF checkpoint prefix (`model.index` +
  `model.data-*` bundle, optionally the `checkpoint` state file), read
  with the data-only `tf.train.load_checkpoint` reader. No graph is
  executed. SavedModel graph execution is out of scope (TASK_42 owns
  graph exchange).
- Variable keys carry TF's `/.ATTRIBUTES/VARIABLE_VALUE` suffix, which
  the converter strips. `_CHECKPOINTABLE_OBJECT_GRAPH` is skipped as
  `non_tensor_leaf`; `save_counter` is skipped as `training_metadata`;
  optimizer slot variables (path segment `Adam`, `SGD`, …) are skipped
  as `optimizer_state`. Any other key shape is rejected.
- Name mapping: `/` becomes `.` (`model/embed_tokens` →
  `model.embed_tokens`); every rename is recorded in `name_mappings`.
  Layout conversion materializes each variable as a contiguous copy.
- Trust: `--trust-level trusted_local|trusted_isolated` plus
  `--acknowledge-untrusted-input` are required before any read. Process
  separation is not a sandbox; there is no untrusted conversion path.

## Pinned toolchain

CPython 3.14.5; `tensorflow==2.22.0` (Apache-2.0), `safetensors==0.7.0`
(Apache-2.0), `numpy==2.5.5` (BSD-3-Clause), `ml_dtypes==0.7.0`
(Apache-2.0) — see `requirements.lock`. The converter refuses lock
drift; lock and converter-source digests are recorded per conversion.
This environment mirrors the TASK_37 TensorFlow harness pins
(`tools/tensorflow-benchmark/`, same CPython/TensorFlow versions).

Budgets (input/output bytes, tensor and skipped-key counts, runtime at
safe boundaries, output-directory disk precheck, single artifact file)
are enforced by the converter and re-enforced by Go record validation.
Diagnostics contain names, dtypes, counts and digests only — never
tensor bytes or leaf values.

## Run

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python convert_checkpoint.py `
  --source path\to\model `
  --output model.safetensors --record model.conversion.json `
  --artifact-id org/model --trust-level trusted_local `
  --acknowledge-untrusted-input
```

## Tests and golden fixture

```powershell
.venv\Scripts\python -m unittest discover -s . -p "test_*.py"
.venv\Scripts\python make_fixtures.py --output ..\..\src\interop\testdata\tensorflow-checkpoint
go test ./src/interop/ -run "TestT403"
```

The golden fixture (checkpoint served by the pinned TF 2.22.0) verifies
in Go without TensorFlow: keys, shapes, dtypes and payload values are
pinned in `framework_conversion_fixture_test.go`. Model parity remains
the TASK_43 gate.
