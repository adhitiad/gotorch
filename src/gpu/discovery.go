package gpu

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// configProvider returns the single descriptor declared by Config. It performs
// no hardware probing; the runtime opt-in and build tag were already checked.
type configProvider struct {
	descriptor accelerator.Descriptor
}

func (p configProvider) Discover(ctx context.Context) ([]accelerator.Descriptor, error) {
	if isNilValue(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return []accelerator.Descriptor{p.descriptor}, nil
}

// Discover returns GPU descriptors for the current runtime target. It returns
// an empty result when either the gotorch_gpu build tag or Config.Enabled is
// absent. Discovery never probes hardware or selects a device.
func Discover(ctx context.Context, config Config) (accelerator.DiscoveryResult, error) {
	if isNilValue(ctx) {
		return accelerator.DiscoveryResult{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return accelerator.DiscoveryResult{}, err
	}
	if err := config.Validate(); err != nil {
		return accelerator.DiscoveryResult{}, err
	}
	if !config.Enabled || !buildTagEnabled {
		return accelerator.DiscoveryResult{Runtime: platform.Current()}, nil
	}

	registry := &accelerator.BackendRegistry{}
	err := registry.Register(accelerator.BackendRegistration{
		Name:     BackendName,
		BuildTag: BuildTag,
		Kind:     accelerator.DeviceKindGPU,
		Targets:  []platform.Target{platform.Current()},
		Provider: configProvider{descriptor: accelerator.Descriptor{
			Device:       config.Device,
			Capabilities: config.Capabilities,
		}},
	})
	if err != nil {
		return accelerator.DiscoveryResult{}, fmt.Errorf("register gpu backend: %w", err)
	}
	return registry.Discover(ctx, accelerator.CurrentDiscoveryOptions(BuildTag))
}

// NewSelector performs Discover and registers every returned descriptor in a
// new independent selector. An empty result produces an empty selector.
func NewSelector(ctx context.Context, config Config) (*accelerator.Selector, error) {
	result, err := Discover(ctx, config)
	if err != nil {
		return nil, err
	}
	selector := accelerator.NewSelector()
	for _, backend := range result.Backends {
		for _, descriptor := range backend.Devices {
			if err := selector.Register(descriptor); err != nil {
				return nil, fmt.Errorf("register discovered gpu device: %w", err)
			}
		}
	}
	return selector, nil
}

// Select resolves one explicit request from a fresh discovery pass. It never
// chooses another device or falls back to CPU.
func Select(ctx context.Context, config Config, request accelerator.Request) (accelerator.Descriptor, error) {
	if err := request.Validate(); err != nil {
		return accelerator.Descriptor{}, err
	}
	if request.Device.Kind != accelerator.DeviceKindGPU {
		return accelerator.Descriptor{}, fmt.Errorf("%w: select device kind %s", errs.ErrInvalidArgument, request.Device.Kind)
	}
	selector, err := NewSelector(ctx, config)
	if err != nil {
		return accelerator.Descriptor{}, err
	}
	return selector.Select(request)
}
