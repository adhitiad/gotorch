# PyTorch checkpoint converter (TASK_40 T40.1/T40.2)

This directory holds the pinned, operator-invoked external converter that
turns a trusted PyTorch checkpoint into a single SafeTensors container plus
a strict `interop.PyTorchConversionRecord` (schema version 1). GoTorch core
never runs this tool and never deserializes pickle: it only validates the
SafeTensors output and the conversion record as pure data.

It is isolated tooling, not part of the Go module:

- `go build ./...` and `go test ./...` never invoke Python.
- The converter is never run automatically by any GoTorch loader.
- Pickle never crosses into Go. This process loads the source locally with
  `torch.load(..., weights_only=True)` as defence in depth, then applies an
  explicit allowlist schema check. `weights_only=True` alone is **not** a
  sandbox and is not treated as one: an optimizer state dict loads fine under
  `weights_only=True`, so non-weight keys are rejected by schema inspection,
  not by the load mode.

## Trust boundary

- Only the operator decides whether a source is trusted. Conversion
  requires `--trust-level trusted_local` or `trusted_isolated` plus
  `--acknowledge-untrusted-input`. There is no untrusted conversion path.
- The acknowledgement declares that the operator verified the source and
  accepts running a framework parser on it. Process separation, a
  container, or `weights_only` does not by itself make untrusted input
  safe; use a dedicated environment (`trusted_isolated`) for sources that
  are not fully trusted locally.
- A file extension is never format evidence. The container is detected by
  structure (`PK\x03\x04` zip vs. `\x80` legacy pickle) and the dialect by
  the loaded schema, never by `.pt`/`.pth`/`.bin`/`.ckpt`.

## Supported input

- Torch zip state dict: a pure tensor map → `torch_zip_state_dict`.
- Torch zip training checkpoint: a map whose `state_dict` is a pure tensor
  map and whose remaining top-level keys are only recognized
  optimizer/scheduler/RNG/training-metadata keys → 
  `torch_zip_training_checkpoint`. Every skipped key is reported in the
  record with a closed-vocabulary reason; an unrecognized key fails the
  conversion instead of being silently discarded.
- Legacy pickle state dict (raw pickle stream of a pure tensor map) →
  `torch_legacy_state_dict`. A training-shaped map in a raw pickle stream
  is rejected.

Rejected, with an actionable diagnostic: serialized `nn.Module` objects and
other custom classes, arbitrary Python objects, non-tensor leaves in a
state dict, optimizer state dicts, sparse/quantized tensors, dtypes without
a SafeTensors mapping (for example float8), tensors with invalid
SafeTensors names, environment drift from `requirements.lock`, budgets
exceeded, and any output that would overwrite the source.

Tied weights (tensors sharing storage) are duplicated as independent
payload entries — the Go SafeTensors reader requires one strictly
contiguous, gapless payload — and the sharing is preserved as an alias
group in the record so model assembly can restore it.

## Pinned toolchain

- CPython 3.14.5
- PyTorch 2.12.0+cpu
- safetensors 0.7.0
- NumPy 2.4.6
- packaging 25.0 (imported by `safetensors.torch`)
- Pin file: `requirements.lock` in this directory. The converter refuses
  to run when the installed environment does not match the lock exactly;
  the lock digest and every dependency are recorded in each record.

Generation is deterministic for this toolchain: tensor names are sorted,
SafeTensors bytes are reproducible, architecture/license/provenance are
explicit operator inputs (never inferred from the payload), and no
wall-clock values are written. `make_fixtures.py` converts twice and
fails unless both runs are byte-identical.

## Run

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python convert_checkpoint.py `
  --source path\to\model.pt `
  --output path\to\model.safetensors `
  --record path\to\model.conversion.json `
  --artifact-id org/model `
  --trust-level trusted_local `
  --acknowledge-untrusted-input
```

Optional identity fields: `--producer` / `--producer-version` (when the
producer is `pytorch`, the declared version must equal the runtime torch
version), `--model-type` / `--model-class`, `--license`, `--publisher`,
`--source-url`, and the `--max-*` budgets. `--overwrite` is required to
replace an existing output; without it the conversion fails before
writing anything.

## Tests and golden fixtures

```powershell
.venv\Scripts\python -m unittest discover -s . -p "test_*.py"
.venv\Scripts\python make_fixtures.py --output ..\..\src\interop\testdata\pytorch-checkpoint
go test ./src/interop/ -run "TestT402|TestT401"
```

`test_convert_checkpoint.py` covers the negative contract that Go cannot
see: structure-based detection, trust/acknowledgement gates, rejection of
module objects, arbitrary Python objects, optimizer state, unsupported
dtype/storage, unrecognized training-checkpoint keys, dependency-lock
drift, alias reporting, skipped-key reporting, and byte determinism.

The golden fixture under `src/interop/testdata/pytorch-checkpoint/` holds
a tied-weight state dict and a Lightning-shaped training checkpoint, each
normalised so the `torch.save` serialization id does not leak wall-clock
entropy into the source digest. `TestT402*` in
`src/interop/pytorch_conversion_fixture_test.go` verifies the records and
payloads in Go without Python. Model parity is not claimed here; it
remains the TASK_43 gate.

## Supply chain and operations (TASK_40 T40.4)

The published workflow is this directory only. Its supply chain is pinned
end to end and recorded in every conversion record:

| Component | Pin | License |
|---|---|---|
| Converter source (`convert_checkpoint.py`, `checkpoint_record.py`) | SHA-256 over `name \0 bytes` pairs, recorded as `converter.sha256` | MIT (repository) |
| CPython | 3.14.5 (venv interpreter) | PSF-2.0 |
| torch | 2.12.0+cpu (`requirements.lock`) | BSD-3-Clause |
| safetensors | 0.7.0 | Apache-2.0 |
| numpy | 2.4.6 | BSD-3-Clause (installed `LICENSE.txt`) |
| packaging | 25.0 | Apache-2.0 OR BSD-2-Clause |

- Install only into a fresh venv from `requirements.lock`; the converter
  refuses to run when any installed version drifts from the lock, and the
  lock digest is recorded per conversion. `.venv/` is gitignored and
  never committed. Conversion itself needs no network.
- Budgets are enforced, not merely recorded: input/output bytes, tensor
  count and skipped-key count fail the conversion in the converter and
  again in Go record validation; `max_runtime_ns` is enforced at safe
  boundaries (before load, after load/prepare, after write, before the
  record) using a monotonic clock; disk usage is pre-checked against the
  output directory free space before anything is written, using a
  conservative estimate (payload + header allowance + record allowance).
  The converter creates at most one transient `.partial` file (atomically
  renamed into the single output artifact) plus the record JSON; the
  record and output must never overwrite the source.
- Logs and diagnostics contain only identifiers, digests, sizes, counts,
  tensor/key **names**, dtypes, and Python type names. Tensor bytes, leaf
  values, and file contents are never printed; framework load failures
  report the exception type only. Tests pin this with sentinel secrets
  and sentinel payloads.
- Process separation is not a sandbox. The converter runs with the
  operator's privileges; `--trust-level trusted_isolated` with
  `--environment dedicated_environment` is the documented posture for
  sources that are not fully trusted locally. See
  `docs/internal/audit/TASK_40_AUDIT_T40.4.md` for the security review
  and residual risks.

## Licensing

The converter glue in this directory is part of this repository (MIT, see
`LICENSE` at the repository root). PyTorch and safetensors are
runtime-only, locally installed dependencies under their own licenses;
they are not vendored or redistributed here.
