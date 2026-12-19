package accelerator_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func hostCPUDevice() accelerator.Device {
	return accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
}

func gpuDevice() accelerator.Device {
	return accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
}

func hostBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: hostCPUDevice(), Kind: accelerator.PlacementHost},
		Ownership: accelerator.OwnershipCaller,
		Bytes:     bytes,
	}
}

func deviceBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: gpuDevice(), Kind: accelerator.PlacementDevice},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
}

func pinnedHostBuffer(bytes int64) accelerator.BufferDescriptor {
	return accelerator.BufferDescriptor{
		Placement: accelerator.Placement{Device: hostCPUDevice(), Kind: accelerator.PlacementPinned},
		Ownership: accelerator.OwnershipAdapter,
		Bytes:     bytes,
	}
}

func TestPlacementValidation(t *testing.T) {
	valid := []accelerator.Placement{
		{Device: hostCPUDevice(), Kind: accelerator.PlacementHost},
		{Device: gpuDevice(), Kind: accelerator.PlacementDevice},
		{Device: hostCPUDevice(), Kind: accelerator.PlacementPinned},
	}
	for _, placement := range valid {
		if err := placement.Validate(); err != nil {
			t.Errorf("Validate(%s) = %v, want nil", placement, err)
		}
		if placement.String() == "" {
			t.Errorf("Placement(%+v).String() is empty", placement)
		}
	}
	if accelerator.PlacementPinned.String() != "pinned" {
		t.Fatalf("PlacementPinned.String() = %q, want pinned", accelerator.PlacementPinned.String())
	}
	if accelerator.PlacementHostMemory != accelerator.PlacementHost ||
		accelerator.PlacementPinnedMemory != accelerator.PlacementPinned ||
		accelerator.PlacementGPUDevice != accelerator.PlacementDevice {
		t.Fatal("explicit memory-class aliases must match canonical placements")
	}

	invalid := []accelerator.Placement{
		{Device: hostCPUDevice(), Kind: accelerator.PlacementInvalid},
		{Device: accelerator.Device{Kind: accelerator.DeviceKindGPU}, Kind: accelerator.PlacementDevice},
		{Device: gpuDevice(), Kind: accelerator.PlacementHost},
		{Device: gpuDevice(), Kind: accelerator.PlacementPinned},
		{Device: hostCPUDevice(), Kind: accelerator.PlacementDevice},
	}
	for _, placement := range invalid {
		wantError(t, placement.Validate(), errs.ErrInvalidArgument)
	}
}

func TestOwnershipValidation(t *testing.T) {
	if !accelerator.OwnershipCaller.Valid() || !accelerator.OwnershipAdapter.Valid() {
		t.Fatal("declared ownership values must be valid")
	}
	if accelerator.OwnershipInvalid.Valid() {
		t.Fatal("invalid ownership must not be valid")
	}
	if accelerator.OwnershipCaller.String() != "caller" || accelerator.OwnershipAdapter.String() != "adapter" {
		t.Fatal("ownership String() values are unstable")
	}
}

func TestBufferDescriptorValidation(t *testing.T) {
	for _, buffer := range []accelerator.BufferDescriptor{hostBuffer(128), deviceBuffer(128), pinnedHostBuffer(128), hostBuffer(0)} {
		if err := buffer.Validate(); err != nil {
			t.Errorf("Validate(%+v) = %v, want nil", buffer, err)
		}
	}
	callerPinned := pinnedHostBuffer(64)
	callerPinned.Ownership = accelerator.OwnershipCaller
	if err := callerPinned.Validate(); err != nil {
		t.Errorf("caller-owned pinned buffer rejected: %v", err)
	}

	invalid := []accelerator.BufferDescriptor{
		{},
		{
			Placement: accelerator.Placement{Device: hostCPUDevice(), Kind: accelerator.PlacementHost},
			Ownership: accelerator.OwnershipAdapter,
			Bytes:     8,
		},
		{
			Placement: accelerator.Placement{Device: gpuDevice(), Kind: accelerator.PlacementDevice},
			Ownership: accelerator.OwnershipCaller,
			Bytes:     8,
		},
		{
			Placement: accelerator.Placement{Device: hostCPUDevice(), Kind: accelerator.PlacementHost},
			Ownership: accelerator.OwnershipCaller,
			Bytes:     -1,
		},
	}
	for _, buffer := range invalid {
		wantError(t, buffer.Validate(), errs.ErrInvalidArgument)
	}
}
