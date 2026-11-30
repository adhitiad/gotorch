# Platform Support Policy

| Platform | Role | Required validation |
|---|---|---|
| Windows AMD64 | Primary production | Native build and tests on Windows runner |
| Linux AMD64 | Compatibility | Native build and tests |
| Linux ARM64 | Compatibility | Native ARM64 tests when runner exists; otherwise cross-build clearly marked |

Release verification runs this matrix on native runners and builds checksummed command binaries for each target; see [release engineering](RELEASE_ENGINEERING.md).

## Optional GPU backend

The optional GPU backend follows the same platform policy but stays opt-in:

| Platform | GPU backend status |
|---|---|
| Windows AMD64 | Opt-in reference backend declared; native build and tests on the primary target. |
| Linux AMD64 | Opt-in reference backend declared; native build and tests on the compatibility target. |
| Linux ARM64 | Opt-in reference backend declared; cross build checked, native ARM64 tests when a runner exists. |

The framework does not require a GPU on any supported platform; see [optional GPU backend](GPU_BACKEND.md).

## Portability rules

- Core packages must not require CGo.
- SIMD code must be isolated by architecture/build constraints and runtime feature checks.
- BLAS/LAPACK adapters are optional and must not block Pure Go builds.
- Use `filepath` and platform-safe file operations.
- Do not assume Unix signals, file locks, mmap semantics, or atomic rename behavior are identical across platforms.
- Validate Windows DLL loading only for optional integrations; core should not depend on vendor DLLs.
