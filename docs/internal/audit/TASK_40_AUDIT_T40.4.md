# TASK_40 — T40.4 Converter Supply Chain and Operations Security Review

> **Status:** Complete — review of the single published conversion workflow
> (`tools/pytorch-checkpoint-converter/`), performed 2026-12-12 against the
> T40.1/T40.2 implementation plus the T40.4 enforcement additions.
> **Scope:** supply-chain pinning, operator trust gates, budget enforcement,
> output validation, and log hygiene for the PyTorch checkpoint converter.
> Model parity remains TASK_43; other frameworks remain T40.3.

## 1. Published workflow inventory

Exactly one workflow is published for PyTorch checkpoint conversion:

| Artifact | Identity |
|---|---|
| `convert_checkpoint.py` + `checkpoint_record.py` | Converter source; record `converter.sha256` is SHA-256 over each `name \0 bytes` pair in that order |
| `requirements.lock` | `name==version` pins only; its SHA-256 is recorded as `converter.dependency_lock_sha256` |
| Golden fixture records (`src/interop/testdata/pytorch-checkpoint/`) | `converter.sha256 = sha256:bf54fab6a5124959877bea95c1a8085485bff8d05eb41c80bb270296e93ce8aa`, lock digest `sha256:13a6569690f3f977669d728722aa3dfc4e51328e54c3c40389dd17db7acca73b` |
| Runtime environment | Fresh venv from the lock only; `.venv/` is gitignored, never committed; conversion performs no network access |

Licenses recorded from installed distribution metadata on 2026-12-12:
converter glue MIT (repository `LICENSE`); CPython 3.14.5 PSF-2.0;
torch 2.12.0+cpu BSD-3-Clause; safetensors 0.7.0 Apache-2.0 (classifier);
numpy 2.4.6 BSD-3-Clause (installed `LICENSE.txt`); packaging 25.0
Apache-2.0 OR BSD-2-Clause (classifiers). Dependencies are runtime-only
local installs; no third-party code or binaries are vendored.

## 2. Enforcement matrix

| Control | Converter (Python) | Go record validation | Notes |
|---|---|---|---|
| Source trust acknowledged | `--trust-level` ∈ {`trusted_local`, `trusted_isolated`} + `--acknowledge-untrusted-input` required before any load | `Trust.OperatorAcknowledged` and level vocabulary required | No untrusted path exists on either side |
| Operator invocation only | CLI entry point only (`main()`); never imported by Go | No Go code path invokes a converter | Core loaders never auto-convert (§2 boundary of TASK_40) |
| Input size (`max_source_bytes`) | Stat check before lock read | `Source.SizeBytes` vs budget; digest/size re-verified when source supplied | |
| Output size (`max_output_bytes`) | Checked on the written artifact | `Output.SizeBytes` vs budget; size/digest re-hashed | |
| Tensor count / skipped keys | `build_record` checks before writing record | Budget checks in record validation | |
| Output files (`max_output_files`) | Exactly one artifact file by construction (one `.partial` renamed atomically) | Single-file manifest required; count vs budget | Record JSON is metadata, not an artifact file |
| Runtime (`max_runtime_ns`) | Monotonic-clock checks before load, after load/prepare, after write, before record | Range `(0, 24h]` only (Go cannot observe elapsed time) | Budget ranges mirrored in `validate_budgets` so converter rejects records Go would reject |
| Disk usage | Free-space precheck on the output directory vs conservative estimate (payload + header/record allowance) before any write | n/a (host property) | Peak usage is the `.partial`→output rename plus record; both bounded by the estimate |
| Overwrite protection | Output ≠ source, record ≠ source, record ≠ output; existing output needs `--overwrite` | Output artifact name fixed by record | |
| Output validation | Header re-read after write; offsets merged into record | Manifest/tensor-manifest validation, SafeTensors reader, digest re-hash (`VerifyPyTorchConversionRecord`) | Independent of the source framework |

## 3. Log hygiene audit

All output sites in the converter were reviewed (`print` occurs only in
`main()`):

- Success stdout: record id, dialect, tensor/alias/skipped counts, output
  bytes, and the operator's own record path. No payload bytes.
- Failure stderr: a single `error: <diagnostic>` line. Diagnostics contain
  identifiers, digests, sizes, counts, tensor/key **names**, dtypes,
  budget numbers, and Python type names. Framework load failures
  (`load_source`) report the exception **type only**, never its message.
- Leaf values and tensor bytes are never interpolated into any diagnostic.

Tests pin this behaviour with sentinels: a secret string leaf value and a
sentinel-byte tensor payload must not appear in captured stdout/stderr of
either a rejected or a successful `main()` run
(`test_diagnostics_never_print_leaf_values`,
`test_success_report_never_prints_tensor_payload`).

## 4. Reproducible evidence

- `make_fixtures.py` converts the pinned golden inputs twice and fails
  unless both runs are byte-identical; regenerating into a fresh
  directory on 2026-12-12 reproduced all six fixture files byte for byte.
- The T40.4 converter changes altered only `converter.sha256` in the
  golden records; source digest
  (`sha256:3982ffcc…f65e`), output digest
  (`sha256:4a8766a4…0671`) and both record ids are unchanged from T40.2.
- Test evidence: Python `unittest` suite (24 tests, including the T40.4
  runtime/disk/budget/log-hygiene cases) and Go `TestT401*`/`TestT402*`
  plus the full `src/interop` package pass without Python. Commands are
  recorded in the tools README and `docs/release/TEST_FIXTURES.md`.

## 5. Residual risks and operator checklist

- **Trust is irreducible.** `weights_only=True`, process separation, and
  containers are defence in depth, not sandboxes. The operator must
  verify source provenance before acknowledging trust; for anything less
  than fully trusted local input use `trusted_isolated` in a dedicated
  environment.
- **Pinned torch is part of the attack surface.** The lock pins torch
  2.12.0+cpu; framework parser vulnerabilities are inherited. Bumping
  the lock requires full fixture regeneration and review, never a
  hand-edited record.
- **The venv is local state.** Install from the lock into a fresh venv
  only; do not commit or transplant `.venv/`; conversion needs no
  network, so an offline run is the expected posture.
- **Digest identity is declaration, not signature.** Converter and lock
  digests prove which sources were declared, not that the operator's
  host was uncompromised. Host integrity remains the operator's duty.
- **Budgets bound known dimensions.** Runtime checks occur at safe
  boundaries, so a single uninterruptible framework call can exceed the
  budget before the next check fires; the budget is a fail-closed
  reporting bound, not a preemption mechanism.

## 6. Verdict

The single published workflow satisfies T40.4: converter source,
toolchain, dependencies, licenses and checksums are pinned and recorded;
trust and operator invocation are mandatory; input/output size, runtime,
disk usage and file count are bounded with enforcement on the converter
side where Go cannot observe them and in Go record validation everywhere
else; output is independently validated by GoTorch readers under
resource limits; and credentials/payloads are kept out of logs by
construction and by test. No additional published workflow exists to
review.
