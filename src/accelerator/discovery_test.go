package accelerator_test

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

func tpuDescriptor(id string) accelerator.Descriptor {
	return accelerator.Descriptor{
		Device: accelerator.Device{Kind: accelerator.DeviceKindTPU, ID: id},
	}
}

func gpuDescriptor() accelerator.Descriptor {
	return accelerator.Descriptor{Device: gpuDevice()}
}

func TestDiscoveryFiltersByOptInAndRuntime(t *testing.T) {
	current := platform.Current()
	if !current.Supported() {
		t.Skipf("unsupported test runtime %v", current)
	}
	alternate := alternateTarget(current)
	allowed := cudaTag()

	cudaProvider := &stubProvider{descriptors: []accelerator.Descriptor{gpuDescriptor()}}
	cuda := validRegistration("cuda", allowed, accelerator.DeviceKindGPU, current)
	cuda.Provider = cudaProvider

	vulkanProvider := &stubProvider{descriptors: []accelerator.Descriptor{
		{Device: accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "vulkan:0"}},
	}}
	vulkan := validRegistration("vulkan", accelerator.BuildTag("gotorch_vulkan"), accelerator.DeviceKindGPU, current)
	vulkan.Provider = vulkanProvider

	tpuProvider := &stubProvider{descriptors: []accelerator.Descriptor{tpuDescriptor("tpu:0")}}
	tpu := validRegistration("tpu", allowed, accelerator.DeviceKindTPU, alternate)
	tpu.Provider = tpuProvider

	registry := &accelerator.BackendRegistry{}
	for _, registration := range []accelerator.BackendRegistration{cuda, vulkan, tpu} {
		if err := registry.Register(registration); err != nil {
			t.Fatal(err)
		}
	}

	result, err := registry.Discover(context.Background(), accelerator.CurrentDiscoveryOptions(allowed))
	if err != nil {
		t.Fatal(err)
	}
	if result.Runtime != current {
		t.Fatalf("result runtime = %v, want %v", result.Runtime, current)
	}
	if len(result.Backends) != 1 || result.Backends[0].Name != "cuda" {
		t.Fatalf("unexpected backends: %+v", result.Backends)
	}
	if len(result.Backends[0].Devices) != 1 || !result.Backends[0].Devices[0].Device.Equal(gpuDevice()) {
		t.Fatalf("unexpected devices: %+v", result.Backends[0].Devices)
	}
	if cudaProvider.calls != 1 || vulkanProvider.calls != 0 || tpuProvider.calls != 0 {
		t.Fatalf("provider calls = cuda:%d vulkan:%d tpu:%d",
			cudaProvider.calls, vulkanProvider.calls, tpuProvider.calls)
	}
}

func TestDiscoveryRejectsInvalidProviderOutput(t *testing.T) {
	current := platform.Current()
	if !current.Supported() {
		t.Skipf("unsupported test runtime %v", current)
	}
	options := accelerator.CurrentDiscoveryOptions(cudaTag())
	duplicate := gpuDescriptor()

	tooMany := make([]accelerator.Descriptor, 257)
	for index := range tooMany {
		tooMany[index] = accelerator.Descriptor{
			Device: accelerator.Device{
				Kind: accelerator.DeviceKindGPU,
				ID:   fmt.Sprintf("cuda:%d", index),
			},
		}
	}

	tests := []struct {
		name    string
		output  []accelerator.Descriptor
		adapter error
		target  error
	}{
		{name: "invalid descriptor", output: []accelerator.Descriptor{{}}, target: errs.ErrInvalidArgument},
		{name: "wrong device kind", output: []accelerator.Descriptor{tpuDescriptor("tpu:0")}, target: errs.ErrInvalidState},
		{name: "duplicate device", output: []accelerator.Descriptor{duplicate, duplicate}, target: errs.ErrInvalidState},
		{name: "provider error", adapter: fmt.Errorf("sdk: %w", errs.ErrUnsupportedBackend), target: errs.ErrUnsupportedBackend},
		{name: "too many devices", output: tooMany, target: errs.ErrInvalidState},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			provider := &stubProvider{descriptors: test.output, err: test.adapter}
			registration := validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, current)
			registration.Provider = provider
			registry := &accelerator.BackendRegistry{}
			if err := registry.Register(registration); err != nil {
				t.Fatal(err)
			}
			_, err := registry.Discover(context.Background(), options)
			wantError(t, err, test.target)
		})
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	provider := &stubProvider{descriptors: []accelerator.Descriptor{duplicate}}
	registration := validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, current)
	registration.Provider = provider
	registry := &accelerator.BackendRegistry{}
	if err := registry.Register(registration); err != nil {
		t.Fatal(err)
	}
	_, err := registry.Discover(ctx, options)
	wantError(t, err, context.Canceled)
	if provider.calls != 0 {
		t.Fatalf("provider called after cancellation: %d", provider.calls)
	}
}

func TestDiscoveryDoesNotSelectDevices(t *testing.T) {
	current := platform.Current()
	if !current.Supported() {
		t.Skipf("unsupported test runtime %v", current)
	}
	provider := &stubProvider{descriptors: []accelerator.Descriptor{gpuDescriptor()}}
	registration := validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, current)
	registration.Provider = provider
	registry := &accelerator.BackendRegistry{}
	if err := registry.Register(registration); err != nil {
		t.Fatal(err)
	}
	result, err := registry.Discover(context.Background(), accelerator.CurrentDiscoveryOptions(cudaTag()))
	if err != nil {
		t.Fatal(err)
	}

	selector := accelerator.NewSelector()
	_, err = selector.Select(accelerator.Request{Device: result.Backends[0].Devices[0].Device})
	wantError(t, err, errs.ErrUnsupportedBackend)
	if err := selector.Register(result.Backends[0].Devices[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := selector.Select(accelerator.Request{Device: gpuDevice()}); err != nil {
		t.Fatal(err)
	}
}

func TestDiscoveryConcurrentRegisterAndDiscover(t *testing.T) {
	const workers = 8
	registry := &accelerator.BackendRegistry{}
	var wg sync.WaitGroup
	failures := make(chan error, workers)
	for index := 0; index < workers; index++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			name := fmt.Sprintf("backend-%02d", index)
			if index%2 == 0 {
				registration := validRegistration(name, cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())
				if err := registry.Register(registration); err != nil {
					failures <- err
				}
				return
			}
			options := accelerator.CurrentDiscoveryOptions(accelerator.BuildTag("gotorch_none"))
			if _, err := registry.Discover(context.Background(), options); err != nil {
				failures <- err
			}
		}(index)
	}
	wg.Wait()
	close(failures)
	for err := range failures {
		t.Error(err)
	}
	if got := len(registry.Backends()); got != workers/2 {
		t.Fatalf("registered backends = %d, want %d", got, workers/2)
	}
}
