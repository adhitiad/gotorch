// Package gpu implements opt-in GPU discovery and bounded tensor transfer using
// the src/accelerator contracts. It does not probe hardware, load a vendor SDK,
// or execute kernels. Device storage is a bounded, adapter-owned reference byte
// buffer in this package, not real GPU memory.
//
// Physical GPU compute execution is a separate, experimental opt-in subpackage:
// src/gpu/vulkan (build tag gotorch_vulkan, Windows AMD64) implements a zero-CGO
// Vulkan compute runtime over src/gpu/shader SPIR-V. Its physical kernel
// execution is not yet verified (the development host's Vulkan driver crashes on
// command-buffer allocation); see docs/internal/planning/TASK_3.md P6. This
// package remains the host-memory reference path and makes no physical claim.
package gpu

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// BuildTag is the mandatory compile-time opt-in for the reference GPU path.
const BuildTag accelerator.BuildTag = "gotorch_gpu"

// BackendName is the deterministic discovery/timeout provenance label.
const BackendName = "gpu-reference"

// HostDevice is the explicit CPU identity used by host-side transfer buffers.
var HostDevice = accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}

const maxTransferTimeout = 15 * time.Minute

// TransferConfig bounds one tensor transfer workflow. Zero values are invalid so
// a caller cannot create an unbounded staging path.
type TransferConfig struct {
	Limits   accelerator.ResourceLimits
	Timeout  time.Duration
	Fallback accelerator.Fallback
}

// DefaultTransferConfig returns bounded defaults for the reference transferer.
func DefaultTransferConfig() TransferConfig {
	return TransferConfig{
		Limits: accelerator.ResourceLimits{
			MaxBytes:      64 << 20,
			MaxBuffers:    16,
			MaxOperations: 64,
		},
		Timeout:  time.Second,
		Fallback: accelerator.FallbackNone,
	}
}

// Validate checks limits, timeout and fallback policy.
func (c TransferConfig) Validate() error {
	if err := c.Limits.Validate(); err != nil {
		return fmt.Errorf("transfer limits: %w", err)
	}
	if c.Timeout <= 0 || c.Timeout > maxTransferTimeout {
		return fmt.Errorf("%w: transfer timeout %s", errs.ErrInvalidArgument, c.Timeout)
	}
	if !c.Fallback.Valid() {
		return fmt.Errorf("%w: transfer fallback %d", errs.ErrInvalidArgument, c.Fallback)
	}
	return nil
}

// Config declares one explicit GPU device and the bounds for transfers to it.
// Discovery is a no-op unless Enabled is true and the binary was compiled with
// the gotorch_gpu build tag.
type Config struct {
	Enabled      bool
	Device       accelerator.Device
	Capabilities accelerator.Capabilities
	Transfer     TransferConfig
}

// DefaultConfig returns a disabled, bounded configuration. Callers must set
// Enabled and Device explicitly before discovery can return a device.
func DefaultConfig() Config {
	return Config{Transfer: DefaultTransferConfig()}
}

// Validate checks bounds and, when enabled, the explicit GPU device.
func (c Config) Validate() error {
	if err := c.Transfer.Validate(); err != nil {
		return err
	}
	if !c.Enabled {
		return nil
	}
	if c.Device.Kind != accelerator.DeviceKindGPU {
		return fmt.Errorf("%w: gpu config device kind %s", errs.ErrInvalidArgument, c.Device.Kind)
	}
	if err := c.Device.Validate(); err != nil {
		return fmt.Errorf("gpu config device: %w", err)
	}
	if !c.Capabilities.Valid() {
		return fmt.Errorf("%w: gpu config capability mask %d", errs.ErrInvalidArgument, c.Capabilities)
	}
	return nil
}
