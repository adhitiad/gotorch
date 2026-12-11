# TASK_34 Qualification Record — T34.5 End-to-End Native SFT

> **Qualification date:** 2026-12-11
> **Repository:** `adhitiad/gotorch`, commits `9ea46bf` (feat) + `c9cbd67` (docs) + `0a5a34c` (CI fix) atop `35538e3`, pushed to `main`
> **Stable package baseline:** `v0.2.7`
> **Host:** AMD Ryzen 5 5600G (6 cores / 12 threads), 16,424,173,568 B RAM, Windows NT 10.0.28000.0 (amd64), Go 1.27.4 windows/amd64
> **Status:** T34.5 qualification executed locally on the declared CI tier, confirmed by the GitHub Actions native matrix (Go CI run 48720542740, all jobs green on commit `0a5a34c`), and the pinned-real-checkpoint tier was subsequently executed locally with the fixture downloaded at the pinned revision (§5 addendum): 2 SGD steps on SmolLM2-135M, checkpoint/restore eval identical. The checkpoint size-bounds fix it required is recorded in §5.

## 1. Declared support boundary for this qualification

| Dimension | Qualified subset (evidence below) |
|---|---|
| Model | Tiny synthetic tied `llama`/`LlamaForCausalLM` assembled through the TASK_32 builder path (`LoadExecutableHuggingFaceCheckpoint`): vocab 260, hidden 8, intermediate 16, 2 layers, 2 query / 1 KV heads, head dim 4, max positions 128, RoPE theta 10000, 3,272 unique parameters (tied embedding/head counted once) |
| Real-checkpoint tier | Pinned `HuggingFaceTB/SmolLM2-135M-Instruct` @ `83212e1e…` behind `TestT34SmolLM2PinnedTrainingQualification` (env-gated; executed locally 2026-12-11 with the fixture downloaded at the pinned revision into a temp directory — §5 addendum). Skips in CI without the fixture. |
| Data | JSONL records under schema `instruction/1` (`instruction`/`input`/`output`), rendered with ChatML template `chatml/1`; EOS `<|im_end|>` is the final trained token; no BOS is prepended |
| Tokenizer | Synthetic ByteLevel+Digits tokenizer (vocab 260) built in-test, revision identity `synthetic-t34/1`; pinned SmolLM2 tokenizer only in the env-gated tier |
| Dtype | Float32 training target (BF16→Float32 conversion is the TASK_32 loader's; float64 models are rejected by the binding) |
| Optimizers | Adam (qualification runs) and SGD (T34.3 behavior suites) via `src/optim`; exponential/constant schedulers; clip norm 1.0 in CLI runs |
| Execution | Eager tape forward/backward on CPU only. No compiled backward, no distributed training, no Python/CGo in the core path (the CLI job is `go run`/`go test` only) |
| Platforms | Windows AMD64 executed locally; Linux AMD64/ARM64 cross-builds pass (below); Linux/macOS execution of the real checkpoint is not claimed |

## 2. Qualification run (CI tier, executed)

Command (also the `cmd/sft` end-to-end test):

```
go test ./cmd/sft -run TestSFTCLIEndToEnd -count=1 -v
```

Configuration: epochs 30, batch size 1, Adam lr 0.05, exponential scheduler γ=0.9, clip norm 1.0, accumulation 1, seed 7, max sequence 128, template `chatml/1`, tokenizer revision `synthetic-t34/1`, source revision `t34-tiny-rev`. Dataset: the first two records of `src/training/testdata/t34_instruction_fixture.jsonl` written inline by the test (SHA-256 of the two-record dataset `86f5085b687e07680a66f12b93ab54c438a3ddfa5be288f2b79a343a5f61c210`; the full 6-record fixture digest is `1c67d875…f2272`, §T34.0).

Observed output (deterministic; identical on rerun):

```
model architecture=llama parameters=3272 vocab=260 dtype=float32 revision=t34-tiny-rev
epoch 1 loss=5.56030942054642
epoch 30 loss=0.9925763566754086
checkpoint saved path=.../sft-checkpoint.bin
reloaded=true eval_loss=0.9792769670253858
inference continuation="One."
```

Corroborating runs in the same session:

- `TestT34LoadedCheckpointTrainsEndToEnd` (batch 2, lr 0.03, 6 epochs): loss 5.5598 → 5.3849, tied embedding changed, finite throughout.
- Loss decrease on this fixture is memorization of two short completions by a 3,272-parameter model. It is **not** a general model-quality claim.

## 3. Checkpoint reload and inference evidence

- CLI job: after training, `cmd/sft` writes the v3 checkpoint, loads a **fresh** model from the checkpoint directory, restores (`Restore`), evaluates (eval loss 0.9793, below the final training epoch loss as expected for a post-training evaluation), and greedily continues the first dataset prompt on the restored weights, producing exactly `One.`
- Resume equivalence (T34.4): interrupted+resumed runs are bit-identical to uninterrupted references (diff 0) both on the scratch binding and through the real TASK_32 loader; identity-mismatched or corrupt checkpoints are rejected before any live state changes.

## 4. Training-step measurements recorded

From `TestT34StepMemoryRecording` (tiny 2-layer fixture, same host/library): per optimizer step +151 tape nodes retained until tape close, +2,580,042 B average `TotalAlloc`, +26,402 mallocs/step, heap +1,826,952 B retained over 4 steps. Tape nodes are append-only; long-run mitigation (autograd prune/reset API or fresh-tape binding) is future work and is not claimed here.

## 5. Verification matrix (this session)

| Check | Command | Result |
|---|---|---|
| Full tests | `go test ./... -count=1` | PASS (no FAIL/panic lines) |
| Race (affected) | `CC=gcc go test -race ./src/training ./src/data ./cmd/sft -count=1` | PASS (default `zig cc` link fails on this host for lack of the Windows `synchronization` library — toolchain limitation, not a test failure) |
| Vet | `go vet ./...` | PASS (exit 0) |
| Format | `gofmt -l cmd src` | clean |
| Cross-builds | `CGO_ENABLED=0 GOOS=linux GOARCH=amd64|arm64 go build ./...`, `GOOS=windows GOARCH=amd64` | PASS (exit 0 each) |
| CLI help | `go run ./cmd/sft -h` | prints flags, exit 0 |
| Real SmolLM2 SFT | `GOTORCH_SMOLLM2_CHECKPOINT_DIR=<temp snapshot> go test ./src/training -run TestT34SmolLM2PinnedTrainingQualification -count=1 -v -timeout 30m` | **PASS (executed 2026-12-11, 181s)**: all 8 pinned digests verified; epoch losses 1.8833 → 1.4418 (2 SGD steps, lr 0.005, clip 1.0, batch 1, one record); eval 1.8833 → 1.1671; sampled embedding elements changed; 1.6 GB checkpoint saved/restored with eval identical after restore (tol 1e-6 asserted). The first execution attempt failed at checkpoint save (`ErrShapeOverflow`): the format's 1 GiB/entry and 256 MiB/file caps are below one float64 optimizer entry (~1.08 GB) plus model (~0.54 GB). Caps raised to 8 GiB/entry and 32 GiB/file (metadata entries separately capped at 1 MiB) with a >1 GiB round-trip regression test (`TestCheckpointLargeOptimizerEntryRoundTrip`); load remains Stat-prechecked and limit-reader bounded, with peak memory scaling with file size (documented at the constants). |
| GitHub native CI matrix | `gh run view 48720542740` (push of `0a5a34c`) | **PASS** — all jobs green: test windows/amd64, linux/amd64, linux/arm64; SIMD experiments on all three platforms; accelerator contracts; OpenBLAS benchmark; Rust worker; version consistency. The first push (run 48719808122) failed only on `TestT34LoadedFailedSaveLeavesNoPartialFile`, whose `os.IsNotExist` assertion is Windows-specific (Linux stat through a regular file returns ENOTDIR); fixed portably in `0a5a34c`. Documentation validation for the feat/docs pushes succeeded (run 48719808159). |
| Docs validation | `.github/scripts/validate-docs.ps1` | PASS |

## 6. Support-matrix and documentation alignment

- `docs/public/guides/MODEL_INTEROP.md`: new `experimental` row for native causal-LM SFT from a loaded decoder with the exact test evidence; the TASK_32 paragraph now distinguishes real-checkpoint SFT (env-gated) from the qualified tiny-fixture path.
- `docs/public/guides/KNOWN_LIMITATIONS.md`: HF bullet corrected (training carve-out) and a TASK_34 SFT bullet added (float32-only, packed rejection, checkpoint boundary, tape growth, DPO/PPO follow-up).
- `docs/public/guides/CORE_CONTRACTS.md`: SFTTrainer/LoadedModelRecipe contracts updated across T34.1–T34.5 (labels, causal shift, accumulation semantics, checkpoint identity/restored-vs-not-restored state).
- `docs/public/usage/{en,id,jp,zh}/cmd-sft.md`: rewritten for the new CLI (flags, contracts, limitations replacing the retired manual-MLP example).
- `docs/public/usage/{en,id,jp,zh}/training.md`: loaded-model SFT bullet added; stale `cmd/sft` small-example limitation corrected.

## 7. Exit-criteria assessment

- Go-native end-to-end SFT job completes for the declared small decoder and dataset: **proven** (§2, CLI test).
- Loss masking, gradient propagation, optimizer updates, frozen-parameter behavior covered by tests: **proven** (T34.2/T34.3 suites).
- Checkpoint save/load/resume validated against uninterrupted reference: **proven bit-identically** (T34.4).
- Builds/runs without Python or a foreign runtime in the core path: **proven** by the Go-only CLI/test runs and `CGO_ENABLED=0` cross-builds.
- Public support matrix states exact model/data-template/dtype/optimizer/platform boundary: **done** (§1, §6), including the executed real-tier evidence and its checkpoint-size fix (§5); the only remaining execution residual is that the real tier is env-gated and therefore skipped wherever the pinned fixture is absent (including GitHub CI).

## 8. Post-qualification bug sweep (same-day follow-up)

A full-codebase bug sweep was run after T34.5 (vet clean; only production `panic(` sites are init-time invariant guards with literal constants; goroutine sites use semaphore/worker bounds; unchecked type assertions: none found; 10-second fuzz runs of `FuzzParseSafetensors`, `FuzzParseHuggingFaceConfig`, `FuzzGGUFParse`, `FuzzTrainingCheckpointUnmarshalBinary`, `FuzzJSONLSourceNext`, `FuzzTokenizerConfigLoad`, `FuzzTensorUnmarshalBinary`, and `FuzzStateDictUnmarshalBinary` passed with no crash corpus). Confirmed bugs in the new T34 code, each reproduced by a failing regression test before the fix:

| Bug | Fix |
|---|---|
| Whitespace-only `input` rendered inconsistently with legacy `SampleText` (and as a blank user line in template mode) | Render inclusion now uses the same trim-space emptiness rule in both modes (`src/data/sft_render.go`) |
| Non-monotonic/reversed token offsets from a defective tokenizer could yield a silently wrong prompt boundary | `promptBoundaryIDs` now validates offsets (in-range, `start<=end`, non-overlapping monotonic) for both encodings before boundary computation |
| Left-padded or holey (non-right-padded) attention accepted by `SFTBatch`, `CollectSFTSamples`, and recipe evaluation, silently treating padding as targets/context | Right-padding pattern (1s then 0s) required in all three paths (`isRightPaddedAttention`) |
| `SFTTrainer.Train` applied earlier samples before discovering a later over-long sample (partial training on invalid input) | All sample lengths and batch sequence lengths are prevalidated before the first step |
| Concurrent `Train`/`TrainBatches` on one `SFTTrainer` raced on accumulator/context state | `runTraining` is guarded by an atomic single-run flag (`ErrInvalidState` for concurrent entry) |

Regression tests: `src/data/sft_bugfix_regression_test.go`, `src/training/sft_bugfix_regression_test.go` (including a `-race` concurrent-train test). Race runs over `autograd`, `nn`, `optim`, `transformer`, and `interop` also passed in this sweep.
