package accelerator_test

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func wantError(t *testing.T, err error, target error) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected error wrapping %v", target)
	}
	if !errors.Is(err, target) {
		t.Fatalf("error = %v, want errors.Is(..., %v)", err, target)
	}
}

func mustCapabilities(t *testing.T, bits ...accelerator.Capability) accelerator.Capabilities {
	t.Helper()
	set, err := accelerator.NewCapabilities(bits...)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestDeviceValidation(t *testing.T) {
	valid := []accelerator.Device{
		{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
		{Kind: accelerator.DeviceKindTPU, ID: "tpu:0"},
		{Kind: accelerator.DeviceKindNPU, ID: "npu:0"},
	}
	for _, device := range valid {
		if err := device.Validate(); err != nil {
			t.Errorf("Validate(%s) = %v, want nil", device, err)
		}
	}
	if got := valid[1].String(); got != "gpu:cuda:0" {
		t.Fatalf("String() = %q, want %q", got, "gpu:cuda:0")
	}
	if !valid[1].Equal(accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}) {
		t.Fatal("Equal() rejected the same explicit device")
	}
	if valid[1].Equal(accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:1"}) {
		t.Fatal("Equal() accepted a different device id")
	}

	invalid := []accelerator.Device{
		{},
		{Kind: accelerator.DeviceKindGPU},
		{Kind: accelerator.DeviceKindInvalid, ID: "gpu:0"},
		{Kind: accelerator.DeviceKindGPU, ID: " gpu:0"},
		{Kind: accelerator.DeviceKindGPU, ID: "gpu:0 "},
		{Kind: accelerator.DeviceKindGPU, ID: "gpu 0"},
		{Kind: accelerator.DeviceKindGPU, ID: strings.Repeat("x", 65)},
	}
	for _, device := range invalid {
		wantError(t, device.Validate(), errs.ErrInvalidArgument)
	}
}

func TestCapabilityValidation(t *testing.T) {
	all := []accelerator.Capability{
		accelerator.CapabilityFP16,
		accelerator.CapabilityBF16,
		accelerator.CapabilityInt8,
		accelerator.CapabilityInt4,
		accelerator.CapabilityTensorCore,
		accelerator.CapabilityMatrixMultiply,
		accelerator.CapabilityConvolution,
	}
	for _, bit := range all {
		if !bit.Valid() {
			t.Errorf("Capability(%d) should be valid", bit)
		}
		if bit.String() == "" || bit.String() == "unknown" {
			t.Errorf("Capability(%d).String() = %q", bit, bit.String())
		}
	}
	if accelerator.Capability(0).Valid() {
		t.Fatal("zero capability should be invalid as a single flag")
	}
	if accelerator.Capability(1 << 20).Valid() {
		t.Fatal("undeclared capability should be invalid")
	}

	if !accelerator.Capabilities(0).Valid() {
		t.Fatal("empty capability set should be valid")
	}
	set, err := accelerator.NewCapabilities(accelerator.CapabilityFP16, accelerator.CapabilityInt8)
	if err != nil {
		t.Fatal(err)
	}
	if !set.Has(accelerator.CapabilityFP16) || !set.Has(accelerator.CapabilityInt8) {
		t.Fatalf("set %s does not contain its members", set)
	}
	if set.Has(accelerator.CapabilityBF16) {
		t.Fatalf("set %s unexpectedly contains bf16", set)
	}
	if !set.Contains(set) {
		t.Fatalf("set %s does not contain itself", set)
	}
	if set.Contains(mustCapabilities(t, accelerator.CapabilityFP16, accelerator.CapabilityBF16)) {
		t.Fatal("Contains accepted a missing capability")
	}
	if _, err := accelerator.NewCapabilities(accelerator.Capability(1 << 20)); err == nil {
		t.Fatal("NewCapabilities accepted an undeclared flag")
	}
}

func TestSelectorRequiresExplicitDevice(t *testing.T) {
	selector := accelerator.NewSelector()
	cpu := accelerator.Descriptor{
		Device:       accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		Capabilities: 0,
	}
	gpu := accelerator.Descriptor{
		Device:       accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
		Capabilities: mustCapabilities(t, accelerator.CapabilityFP16),
	}
	for _, descriptor := range []accelerator.Descriptor{cpu, gpu} {
		if err := selector.Register(descriptor); err != nil {
			t.Fatal(err)
		}
	}

	_, err := selector.Select(accelerator.Request{})
	wantError(t, err, errs.ErrInvalidArgument)

	got, err := selector.Select(accelerator.Request{Device: gpu.Device})
	if err != nil {
		t.Fatal(err)
	}
	if !got.Device.Equal(gpu.Device) || got.Capabilities != gpu.Capabilities {
		t.Fatalf("selected %+v, want %+v", got, gpu)
	}

	missing := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:9"}
	_, err = selector.Select(accelerator.Request{Device: missing})
	wantError(t, err, errs.ErrUnsupportedBackend)

	gpuOnly := accelerator.NewSelector()
	if err := gpuOnly.Register(gpu); err != nil {
		t.Fatal(err)
	}
	_, err = gpuOnly.Select(accelerator.Request{Device: cpu.Device})
	wantError(t, err, errs.ErrUnsupportedBackend)
}

func TestSelectorEnforcesCapabilities(t *testing.T) {
	selector := accelerator.NewSelector()
	device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	if err := selector.Register(accelerator.Descriptor{
		Device:       device,
		Capabilities: mustCapabilities(t, accelerator.CapabilityFP16),
	}); err != nil {
		t.Fatal(err)
	}

	required, err := accelerator.NewCapabilities(accelerator.CapabilityFP16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := selector.Select(accelerator.Request{Device: device, Required: required}); err != nil {
		t.Fatal(err)
	}
	required, err = accelerator.NewCapabilities(accelerator.CapabilityFP16, accelerator.CapabilityBF16)
	if err != nil {
		t.Fatal(err)
	}
	_, err = selector.Select(accelerator.Request{Device: device, Required: required})
	wantError(t, err, errs.ErrUnsupportedOperation)
}

func TestSelectorRejectsInvalidRegistration(t *testing.T) {
	var nilSelector *accelerator.Selector
	wantError(t, nilSelector.Register(accelerator.Descriptor{}), errs.ErrInvalidArgument)
	_, err := nilSelector.Select(accelerator.Request{})
	wantError(t, err, errs.ErrInvalidArgument)
	if devices := nilSelector.Devices(); devices != nil {
		t.Fatalf("nil selector Devices() = %v, want nil", devices)
	}
	if _, ok := nilSelector.Capabilities(accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}); ok {
		t.Fatal("nil selector reported capabilities")
	}

	selector := accelerator.NewSelector()
	wantError(t, selector.Register(accelerator.Descriptor{}), errs.ErrInvalidArgument)
	device := accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
	if err := selector.Register(accelerator.Descriptor{Device: device}); err != nil {
		t.Fatal(err)
	}
	wantError(t, selector.Register(accelerator.Descriptor{Device: device}), errs.ErrInvalidState)

	if _, ok := selector.Capabilities(device); !ok {
		t.Fatal("registered device not found by Capabilities")
	}
	if _, ok := selector.Capabilities(accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:1"}); ok {
		t.Fatal("unregistered device reported by Capabilities")
	}
}

func TestSelectorDevicesAreDeterministic(t *testing.T) {
	selector := accelerator.NewSelector()
	devices := []accelerator.Device{
		{Kind: accelerator.DeviceKindGPU, ID: "cuda:1"},
		{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"},
	}
	for _, device := range devices {
		if err := selector.Register(accelerator.Descriptor{Device: device}); err != nil {
			t.Fatal(err)
		}
	}
	got := selector.Devices()
	want := []accelerator.Device{devices[1], devices[2], devices[0]}
	for index := range want {
		if !got[index].Equal(want[index]) {
			t.Fatalf("Devices()[%d] = %s, want %s", index, got[index], want[index])
		}
	}
}

func TestSelectorBoundedConcurrency(t *testing.T) {
	selector := accelerator.NewSelector()
	const workers = 8
	var wg sync.WaitGroup
	errors := make(chan error, workers)
	for index := 0; index < workers; index++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: fmt.Sprintf("cuda:%d", index)}
			if err := selector.Register(accelerator.Descriptor{Device: device}); err != nil {
				errors <- err
				return
			}
			if _, err := selector.Select(accelerator.Request{Device: device}); err != nil {
				errors <- err
			}
		}(index)
	}
	wg.Wait()
	close(errors)
	for err := range errors {
		t.Error(err)
	}
	if got := len(selector.Devices()); got != workers {
		t.Fatalf("registered devices = %d, want %d", got, workers)
	}
}

func TestUndeclaredCapabilityMaskIsRejected(t *testing.T) {
	selector := accelerator.NewSelector()
	_, err := selector.Select(accelerator.Request{
		Device:   accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		Required: accelerator.Capabilities(1 << 31),
	})
	wantError(t, err, errs.ErrInvalidArgument)
}
