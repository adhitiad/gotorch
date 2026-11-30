# `gpu` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/gpu`

## Summary

`gpu` provides the opt-in GPU backend reference path: explicit device discovery, explicit device selection and bounded host-to-device and device-to-host tensor transfer. It does not probe hardware, load a vendor runtime, allocate device memory or execute kernels.

## Usage

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
)

func main {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	descovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		return err
	}

	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		return err
	}

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		return err
	}
	defer buffer.Close()
	_, err = transferer.ToHost(context.Background(), buffer)
	if err != nil {
		return err
	}
	_ = receipt
}
```

## Contracts

- Discovery requires both the `gotorch_gpu` build tag and an enabled configuration.
- Selection is explicit and never falls back to another device.
- Transfer is bounded by resource limits, timeout and an explicit fallback policy.

## Limitations

- The package does not execute GPU kernels, claim capability support or provide parity evidence.
- Mixed precision and tolerance policy is declared through `gpu.PrecisionPolicy`; unsupported compute dtypes fail explicitly.

## See also

- [`accelerator` package](accelerator.md)
- [Optional GPU backend guide](../../guides/GPU_BACKEND.md)
