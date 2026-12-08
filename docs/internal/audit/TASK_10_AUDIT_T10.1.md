# TASK 10 Audit — T10.1 Stable API & ergonomics

> Date: 2026-12-07
> Scope: focused audit for TASK_10 / T10.1 item 1 (naming, error messages/sentinels, config objects, context usage, ownership, zero-value behavior).
> Method: code inspection of selected public packages (`tensor`, `autograd`, `training`, `inference`, `data`, `compiler`, `distributed`) + existing tests.
> Status: partial audit snapshot.

## 1. Context usage
- Context-first pattern is used in execution paths where cancellation matters: `compiler.CPUExecutor.Execute(ctx,...)`, `compiler.ExecutionEngine.Run(ctx,...)`, `distributed.CollectiveEngine` ops (`Broadcast/AllReduce/.../Barrier(ctx,...)`), `training`/`generation`/`inference` runtime paths.
- Constructors/config validators are generally pure (`New*`, `Validate() error`) and do not take context.
- No obvious context-last API in inspected execution surfaces.

## 2. Error messages/sentinels
- Errors are returned (not panic for normal invalid input) across inspected packages; wrapped errors use `fmt.Errorf("%w: ...", errs.Err...)`.
- Sentinel/domain errors are centralized in `src/errs` (e.g. `ErrInvalidArgument`, `ErrInvalidState`, `ErrResourceExhausted`, `ErrUnsupportedOperation`, `ErrUnsupportedBackend`).
- Error strings are English (matches AGENTS/API contract).

## 3. Config objects and validation
- Explicit config structs with `Validate()` are common: `distributed.DDPConfig.Validate()`, `distributed.CheckpointConfig.Validate()`, `inference.ModelLimits.withDefaults()/Validate()`, `generation.SamplingConfig.Validate()`, `generation.CachePolicy.Validate()`, compiler/session/cache configs have constructors/defaults.
- Follow-up closed: `training.GradientClipConfig`, `distributed.GradientSyncConfig`, `distributed.NetworkCollectiveConfig`, and `distributed.TCPTransportConfig` now expose pure `Validate() error` methods; the matching constructors call them before allocating resources. `compiler.DefaultSessionConfig()` provides the explicit default constructor because `SessionConfig` has no invalid zero-value state.
- Pattern is mostly consistent: config struct + `New*`/`Default*` + `Validate()`.

## 4. Ownership / zero-value behavior
- Resource-owning types document ownership: tensors/variables/caches/sessions/runtimes have `Close()` semantics; KV cache and prefix cache retain/close tensor handles.
- Zero-value safety is not universal. Many runtime objects require constructors (`NewSession`, `NewGenerator`, `NewModelRuntime`, `NewDDPTrainer`, registry constructors). Nil/zero receivers are guarded in some newer code (`TextGenerator.Generate` returns error for nil generator; `ModelRuntime` methods validate state), but this is not a uniform contract across all packages.
- Copy-safety is mixed/implicit: some types contain mutexes/state and should not be copied after first use (`TextGenerator` now documented as not copy-safe; other runtime/session types should be audited similarly).

## 5. Gaps / follow-ups (actionable)
1. Publish a package-by-package zero-value/nil-receiver contract (safe error vs must-construct) for public runtime types.
2. Add/standardize "must not be copied after first use" notes where mutex/stateful ownership exists.
3. Add migration notes for recent additive API changes (e.g. `TextGenerator.CachePolicy/PrefixCache`, `LoadTextModelBundle`, OpenCL `DiscoverProbed`/`Diagnose`) in release notes/API docs as appropriate.
4. ~~Add API examples/smoke tests for public workflows named by T10.1 (tensor/autograd/training/inference/data/compiler/distributed).~~ Closed: runnable `Example*` functions now exist in `src/tensor`, `src/autograd`, `src/training`, `src/inference`, `src/compiler`, and `src/distributed`; `src/data` already had them. `go test ./src/tensor ./src/autograd ./src/training ./src/inference ./src/compiler ./src/distributed -run Example -count=1` PASS.

## 6. Evidence

- `go test ./src/cli ./src/registry ./src/inspect ./src/profiler ./src/extension ./cmd/gotorch -count=1` PASS (T10.0 baseline).
- `go test ./src/generation ./src/inference ./src/interop -count=1` PASS after recent T9 changes.
- `go test ./... -count=1` PASS for the constructor/validation + example changes (2026-12-08).
- `go test -race ./src/tensor ./src/autograd ./src/training ./src/inference ./src/compiler ./src/distributed -count=1` PASS with `CC=gcc` (local default `zig cc` cannot link the Windows race runtime's `synchronization` library).
- `go vet ./...` PASS; `powershell -File .github\scripts\validate-docs.ps1` PASS.
- Code inspection references: `src/errs/*`, `src/compiler/*`, `src/distributed/*`, `src/generation/*`, `src/inference/*`, `src/inspect/*`, `src/registry/*`.