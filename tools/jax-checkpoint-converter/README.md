# JAX/Flax checkpoint converter (TASK_40 T40.3)

Operator-invoked, pinned external converter that turns a trusted
Orbax standard checkpoint into one SafeTensors container plus a strict
`interop.FrameworkConversionRecord` (schema version 1). GoTorch core
never runs this tool and never opens an Orbax checkpoint.

## Boundary and dialect

- Input is an Orbax checkpoint directory in the standard
  tensorstore/OCDBT layout, restored with the data-only
  `StandardCheckpointer().restore()` (no target pytree). Pickle-based
  `flax.serialization` bytes are **not** an accepted dialect.
- Only the top-level `params` subtree (the Flax convention) is exported.
  Recognized top-level training keys (`step`, `epoch`, `global_step`)
  are skipped as `training_metadata`; any other top-level key rejects
  the conversion instead of being silently discarded.
- Name mapping: the `params/` prefix is stripped and remaining `/`
  separators become `.` (`params/dense/kernel` → `dense.kernel`); every
  rename is recorded. Non-string pytree keys and non-array leaves
  reject. Layout conversion materializes each leaf as a contiguous
  NumPy copy.
- Trust: `--trust-level trusted_local|trusted_isolated` plus
  `--acknowledge-untrusted-input` are required before any restore.
  Process separation is not a sandbox; there is no untrusted path.
- Orbax checkpoint directories are not byte-stable across saves
  (random OCDBT object ids), so each generated source instance is
  pinned together with its record; regeneration re-pins both while
  payload values stay locked by the Go test.

## Pinned toolchain

CPython 3.14.5; `jax==0.12.1` (Apache-2.0), `orbax-checkpoint==0.12.13`
(Apache-2.0), `flax==0.12.12` (Apache-2.0), `safetensors==0.7.0`
(Apache-2.0), `numpy==2.5.5` (BSD-3-Clause), `ml_dtypes==0.7.0`
(Apache-2.0) — see `requirements.lock`. Flax is used only to build the
fixture params pytree; conversion itself needs JAX + Orbax. The
converter refuses lock drift; lock and converter-source digests are
recorded per conversion.

Budgets are enforced as in the TensorFlow/PyTorch converters (bytes,
counts, runtime boundaries, disk precheck, single artifact file;
diagnostics never contain leaf values or payload bytes).

## Run

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python convert_checkpoint.py `
  --source path\to\orbax-checkpoint `
  --output model.safetensors --record model.conversion.json `
  --artifact-id org/model --trust-level trusted_local `
  --acknowledge-untrusted-input
```

## Tests and golden fixture

```powershell
.venv\Scripts\python -m unittest discover -s . -p "test_*.py"
.venv\Scripts\python make_fixtures.py --output ..\..\src\interop\testdata\jax-checkpoint
go test ./src/interop/ -run "TestT403"
```

The golden fixture (Flax params pytree saved via Orbax 0.12.13)
verifies in Go without JAX/Flax; payload values are pinned in
`framework_conversion_fixture_test.go`. Model parity remains the
TASK_43 gate.
