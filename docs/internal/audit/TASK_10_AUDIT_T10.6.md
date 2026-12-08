# TASK 10 Audit — T10.6 Documentation, examples, and tutorials

> Date: 2026-12-07
> Scope: TASK_10 / T10.6.

## Evidence

- Progressive examples exist in `cmd/examples` (`inference`, `training`, `mlp`, `transformer`, `distributed`, `compiled`, `interop`, `backend`) and are exercised by `cmd/examples/examples_test.go`.
- Local verification: `go test ./cmd/examples -count=1` PASS. CI runs `go test ./...` (includes cmd/examples).
- Public guides exist: `PROGRESSIVE_TUTORIALS.md`, `GO_MODEL_WORKFLOWS.md`, `EXTENSION_POLICY.md`, `CLI_CONTRACT.md`, `INSPECTION_REGISTRY.md`, etc.

## Gaps

- No single end-to-end executable workflow covers model discovery -> load -> infer -> fine-tune -> export -> serve across supported features (some parts not implemented/connected as one workflow).
- Architecture-specific examples with explicit compatibility status are limited/missing.
- Extension developer guide is policy-level; troubleshooting playbook is not centralized.
- Some public docs referenced internal planning IDs/paths; these need cleanup to keep public docs behavior-focused.

## Status

- Item 1 partially evidenced (progressive examples + tests). Item 2-4 not met.
## Update (2026-12-07, follow-up)

- Added architecture-specific example: `cmd/examples arch` + test; shows explicit HF architecture compatibility status.
- Added `docs/public/guides/EXTENSION_DEVELOPER_GUIDE.md` (minimal compile-time starter + rules).
- Removed remaining internal planning TASK/T IDs from public docs.
- Remaining gap: single end-to-end executable workflow (discover -> load -> infer -> fine-tune -> export -> serve) still not available as one supported workflow.
## Update (2026-12-07, end-to-end subset workflow)

- Added `cmd/examples bundle` (`cmd/examples/bundle_workflow.go`) for supported decoder-only local subset:
  - export synthetic decoder-only bundle
  - verify bundle (`inspect.Bundle`)
  - load bundle (`inference.LoadTextModelBundle`)
  - generate/infer
  - export new bundle
  - serve locally (`app/serving` httptest `/v1/infer`)
- Fine-tune step is explicit `skipped` (not supported/claimed for this bundle runtime path).
- Test: `TestBundleWorkflowExampleOutput` PASS (`go test ./cmd/examples -count=1`).