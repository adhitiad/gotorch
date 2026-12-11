package accelerator

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// AdapterBackendStatus reports one discovered adapter and the descriptors it returned.
type AdapterBackendStatus struct {
	Name         string
	BuildTag     AdapterBuildTag
	Kind         AdapterKind
	Capabilities AdapterCapabilities
	Devices      []AdapterDescriptor
}

// AdapterDiscoveryResult is a snapshot for one runtime target. An empty result is
// valid and means that no opted-in adapter was compatible.
type AdapterDiscoveryResult struct {
	Runtime  platform.Target
	Adapters []AdapterBackendStatus
}

// Discover resolves registered adapters for the exact runtime target and
// allowed build tags. Providers are called without the registry lock. Results
// are validated before they are returned; discovery never selects a device.
func (r *AdapterRegistry) Discover(ctx context.Context, options AdapterDiscoveryOptions) (AdapterDiscoveryResult, error) {
	if r == nil || isNilValue(ctx) {
		return AdapterDiscoveryResult{}, fmt.Errorf("%w: registry and context are required", errs.ErrInvalidArgument)
	}
	if err := options.Validate(); err != nil {
		return AdapterDiscoveryResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return AdapterDiscoveryResult{}, err
	}

	r.mu.RLock()
	snapshot := append([]AdapterRegistration(nil), r.registrations...)
	r.mu.RUnlock()

	allowed := make(map[AdapterBuildTag]struct{}, len(options.AllowedAdapterBuildTags))
	for _, tag := range options.AllowedAdapterBuildTags {
		allowed[tag] = struct{}{}
	}
	result := AdapterDiscoveryResult{Runtime: options.Runtime, Adapters: make([]AdapterBackendStatus, 0, len(snapshot))}
	seenDevices := make(map[Device]struct{})
	deviceCount := 0
	for _, registration := range snapshot {
		if _, ok := allowed[registration.BuildTag]; !ok {
			continue
		}
		if !supportsRuntime(registration.Targets, options.Runtime) {
			continue
		}
		if err := ctx.Err(); err != nil {
			return AdapterDiscoveryResult{}, err
		}
		descriptors, err := registration.Provider.Discover(ctx)
		if err != nil {
			return AdapterDiscoveryResult{}, fmt.Errorf("discover adapter %s: %w", registration.Name, err)
		}
		if len(descriptors) > maxDevicesPerBackend {
			return AdapterDiscoveryResult{}, fmt.Errorf("%w: adapter %s returned %d devices",
				errs.ErrInvalidState, registration.Name, len(descriptors))
		}
		status := AdapterBackendStatus{
			Name:         registration.Name,
			BuildTag:     registration.BuildTag,
			Kind:         registration.Kind,
			Capabilities: registration.Capabilities,
			Devices:      make([]AdapterDescriptor, 0, len(descriptors)),
		}
		for _, descriptor := range descriptors {
			if err := descriptor.Validate(); err != nil {
				return AdapterDiscoveryResult{}, fmt.Errorf("adapter %s descriptor: %w", registration.Name, err)
			}
			if descriptor.Device.Kind != adapterDeviceKind(registration.Kind) {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: adapter %s returned device %s",
					errs.ErrInvalidState, registration.Name, descriptor.Device)
			}
			if _, ok := seenDevices[descriptor.Device]; ok {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: duplicate device %s", errs.ErrInvalidState, descriptor.Device)
			}
			if deviceCount >= maxDevicesPerResponse {
				return AdapterDiscoveryResult{}, fmt.Errorf("%w: discovery device limit %d reached",
					errs.ErrInvalidState, maxDevicesPerResponse)
			}
			seenDevices[descriptor.Device] = struct{}{}
			deviceCount++
			status.Devices = append(status.Devices, descriptor)
		}
		result.Adapters = append(result.Adapters, status)
	}
	return result, nil
}
