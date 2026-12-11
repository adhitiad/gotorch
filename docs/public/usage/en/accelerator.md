# `accelerator` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/accelerator`

## Summary

`accelerator` defines the accelerator contract: devices, capabilities, backends, coverage, placement, resources, selection and transfer receipts. It is the boundary used by the optional GPU backend.

## Usage

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	config.Capabilities = accelerator.Capabilities(accelerator.CapabilityFP16)

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery
}
```

## Contracts

- Device identity, capability requirements and backend registration are explicit.
- Transfer requests and receipts are validated before execution.
- Coverage entries distinguish unsupported, reference, experimental and parity-verified states.

## Limitations

- The package defines contracts and metadata; concrete execution requires an accelerator backend implementation.

## See also

- [`gpu` package](gpu.md)
- [Optional GPU backend guide](../../guides/GPU_BACKEND.md)
