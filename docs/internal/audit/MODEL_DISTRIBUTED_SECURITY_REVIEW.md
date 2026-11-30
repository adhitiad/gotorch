# Model and Distributed Boundary Security Review

- **Task IDs:** P13-002, P13-003
- **Review date:** 2026-11-30
- **Reviewed tree:** local `main` working tree; base commit `3a1961b` plus uncommitted P13-001 documentation changes
- **Scope:** `src/interop`, `src/tensor`, `src/shape`, `src/compiler`, `src/distributed`
- **Method:** source-first review plus native Go fuzz smoke runs and explicit regression tests
- **Public counterpart:** `docs/public/guides/SECURITY_REVIEW.md`

## Result

The review confirmed ten actionable issues at untrusted-input boundaries. All ten are fixed in the working tree with regression tests. Two fuzz targets reproduced panics before the fixes: `FuzzGraphValidate` and `FuzzMessageUnmarshalBinary`. Their minimized inputs are retained as ordinary regression seeds under the matching package's `testdata/fuzz/` directory.

The module remains on `go 1.27.4` and `github.com/ebitengine/purego v0.11.3`; no `v0.9.x` dependency remains in `go.mod` or `go.sum`.

## Findings and fixes

| ID | Severity | Surface | Finding | Fix | Regression |
|---|---|---|---|---|---|
| SEC-01 | Medium | `src/compiler/graph.go` | `Graph.Validate` dereferenced nil inputs and traversed producer pointers without checking that the producer belonged to the graph; malformed graph data could panic. | Added nil, registration and identity checks; producer links must match an actual declared output; cycle detection still reports `ErrGraphCycle`. | `TestGraphValidateRejectsMalformedIR`; `FuzzGraphValidate` seed under `src/compiler/testdata/fuzz/`. |
| SEC-02 | High | `src/distributed/message.go` | `Message.UnmarshalBinary` read fixed offsets without checking every field boundary; truncated wire data caused an index-out-of-range panic. | Rewrote decoding with a checked chunk helper before every read and before allocation. | `TestMessageUnmarshalBinaryBoundary`; `FuzzMessageUnmarshalBinary` seed under `src/distributed/testdata/fuzz/`. |
| SEC-03 | Medium | `src/distributed/message.go` | Decoded `RunID`, `WorkerID` and payload aliased the caller's receive buffer, and payload allocation happened before the declared limit was enforced. | Copies all variable fields, rejects payload length over `MaxMessageSize` before allocation, rejects trailing bytes, validates the message-type range and leaves the receiver unchanged on failure. | `TestMessageUnmarshalBinaryBoundary`. |
| SEC-04 | Medium | `src/distributed/transport.go` | `NoopTransport.Close` closed `messages` while `Send`/`Recv` could still select on it, producing a send-on-closed-channel panic. | Added a separate `done` channel; close is idempotent, all paths observe closure and a negative buffer size is normalized to zero. | `TestNoopTransportCloseIsSafe`. |
| SEC-05 | Medium | `src/distributed/state.go` | Re-registering a worker with a new rank replaced its identity but left the old rank mapping in `byRank`, allowing stale routing and duplicate-rank bypass. | Updates `byRank` atomically under the existing lock and rejects ranks held by another worker. | `TestMembershipRankRemappingAndDuplicates`. |
| SEC-06 | Medium | `src/distributed/limits.go` | Tensor byte accounting multiplied signed values without overflow or negative checks; nil messages dereferenced in `MessageLimitChecker.Check`. | Rejects negative sizes, checks `numElements * elementSize` against the signed 64-bit maximum and handles nil messages. | `TestDistributedBoundaryLimitsAndIdentity`. |
| SEC-07 | Low | `src/distributed/identity.go`, `src/distributed/message.go` | Identifier strings accepted control characters, invalid UTF-8 and unbounded length. | Shared `validateIDString` enforces 1–256 bytes, valid UTF-8, no control characters and non-blank content for identities and decoded messages. | `TestDistributedBoundaryLimitsAndIdentity`. |
| SEC-08 | Medium | `src/distributed/collectives.go` | `nextSeq` was mutated without holding the engine mutex and four collectors dereferenced a nil tensor. Sequence state also leaked after cancellation or timeout. | Added `nextSequence` under the mutex with exhaustion handling, `validateCollective` before dispatch, and cleanup of pending/done state on every exit path. | `TestCollectiveSequenceIsBounded`, `TestCollectiveRejectsNilTensor`. |
| SEC-09 | Low | `src/distributed/worker.go` | `Activate` accepted transitions from terminal or active states; `Heartbeat` accepted workers that had left or failed. | Enforced legal source states and world-size consistency during registration. | `TestWorkerLifecycleRejectsInvalidTransitions`. |
| SEC-10 | Low | `src/compiler/graph.go` | `GraphID()` always returned zero, so distinct graphs and execution/memory plans shared an identifier. | Allocates a non-zero process-local ID with a CAS loop; zero remains reserved for a nil graph. `execution_test.go` now compares the plan ID with its graph ID. | `TestGraphIDIsStableAndUnique`, updated `TestNewExecutionPlan`. |

## Surfaces with no confirmed issue

- `src/interop` parsers already apply byte budgets, field validation, duplicate-field rejection and digest checks. Fuzz smoke runs found no panic or invariant violation.
- `src/tensor/serialization.go` validates magic, version, dtype, shape and byte length before allocation. Fuzz smoke runs found no canonical-round-trip violation.
- `src/shape/shape.go` validates dimensions and overflow before computing element counts. Fuzz smoke runs found no invalid rank/dimension result.
- `NoopAuthenticator` is explicitly a local-test contract. It is not presented as production authentication anywhere in published documentation.

## Fuzz targets added

| Package | File | Targets |
|---|---|---|
| `src/interop` | `fuzz_test.go` | `FuzzParseModelCompatibilityManifest`, `FuzzParseNative`, `FuzzParseSafetensorsIndex`, `FuzzParseHuggingFaceConfig`, `FuzzParseHuggingFaceGeneration`, `FuzzParseONNX` |
| `src/tensor` | `serialization_fuzz_test.go` | `FuzzTensorUnmarshalBinary` |
| `src/shape` | `fuzz_test.go` | `FuzzShapeNew` |
| `src/compiler` | `graph_fuzz_test.go` | `FuzzGraphValidate` |
| `src/distributed` | `fuzz_test.go` | `FuzzMessageUnmarshalBinary` |

Every harness bounds input length internally. Harnesses use only in-memory parsers and do not open files or network connections. Seeds come from existing valid fixtures where available, and the two failure-minimizing seeds are retained as described above.

## Public API impact

- Narrowed accepted input: message wire data with unknown type, trailing bytes or oversized declared payload is rejected; identifiers with control characters, invalid UTF-8 or length outside 1–256 bytes are rejected. These inputs had no documented compatibility guarantee.
- `GraphID()` now returns a non-zero process-local identifier instead of always returning zero. This matches the graph identity contract and changes plan and memory-plan labels; no signature changed.
- Internal state and in-memory transport cleanup changed. No exported signature, serialized format or sentinel error identity changed.
- Security-relevant narrowing is recorded in `CHANGELOG.md` and described in `docs/public/guides/SECURITY_REVIEW.md`.

## Verification evidence

Commands were run from the repository root on Windows AMD64 with Go 1.27.4.

- `gofmt -l .` — clean.
- `go vet ./...` — passed.
- `go build ./...` — passed.
- `go test ./... -count=1` — passed for the root module, all `cmd/` packages and all `src/` packages after all code and documentation changes.
- Cross-builds passed with `GOOS=windows GOARCH=amd64`, `GOOS=linux GOARCH=amd64` and `GOOS=linux GOARCH=arm64`.
- `git diff --check` — no whitespace errors; CRLF normalization notices are expected on this checkout.
- `powershell -NoProfile -File .github/scripts/validate-docs.ps1` — passed, including with `docs/internal/` removed from a temporary copy of the tree.
- Final fuzz smoke runs after all fixes: `FuzzGraphValidate` 1,175,515 executions PASS; `FuzzMessageUnmarshalBinary` 518,647 executions PASS. Earlier post-fix runs also passed with 1,256,719 and 648,573 executions respectively.
- Earlier fuzz smoke runs: `FuzzShapeNew` 649,866 executions PASS; `FuzzTensorUnmarshalBinary` 912,165 executions PASS; `FuzzParseModelCompatibilityManifest` 31,624 executions PASS; `FuzzParseNative` 393,563 executions PASS; `FuzzParseSafetensorsIndex` 169,842 executions PASS; `FuzzParseHuggingFaceConfig` 18,598 executions PASS; `FuzzParseHuggingFaceGeneration` 42,997 executions PASS; `FuzzParseONNX` 102,255 executions PASS.
- `go test -race ./...` could not run locally because no C compiler is available for cgo (`gcc` missing from `PATH`). Linux race verification is delegated to native CI.

## Limitations

- No commit or push was made for these changes; the working tree is the unit of review.
- Cross-platform builds and benchmark runs are not claimed unless explicitly listed above.
- Fuzz smoke durations are short. A dedicated long-running fuzz job is still recommended before a production release.
