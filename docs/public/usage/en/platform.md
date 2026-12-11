# `platform` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/platform`

## Summary

`platform.Target` maps an OS/architecture pair to a `SupportLevel`. The package is for static compatibility decisions, not runtime SIMD capability detection.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	target := platform.Current()
	fmt.Println(target.OS, target.Arch, target.SupportLevel(), target.Supported)

	custom := platform.Target{OS: "linux", Arch: "arm64"}
	fmt.Println(custom.Supported, custom.SupportLevel())
}
```

## Contracts

- Primary platform: Windows AMD64. Compatibility platforms: Linux AMD64 and Linux ARM64.
- `SupportLevel` describes the CI validation commitment, not a guarantee that all features are available on all targets.
- `Supported` is true for targets in the validated matrix.
- Runtime CPU feature detection lives in `compute.DetectCPUFeatures`.

## Limitations

- No GPU/CUDA/DirectML/CGo support in the core platform contract. GPU, TPU and NPU are not execution backends; `src/device` only reports GPU information passively. Optional accelerator support remains experimental and is not implemented in the core platform.
- `Current` reads `runtime.GOOS`/`runtime.GOARCH`; it does not check OS versions or microarchitecture.

## See also

- [Platform matrix](../../guides/PLATFORMS.md)
- [`compute` package](compute.md)
