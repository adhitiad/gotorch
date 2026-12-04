//go:build !windows

package opencl

// PlatformInfo adalah hasil probe platform OpenCL dari runtime vendor.
type PlatformInfo struct {
	Name   string
	Vendor string
}

// DeviceInfo adalah hasil probe device OpenCL dari runtime vendor.
type DeviceInfo struct {
	Platform        PlatformInfo
	Name            string
	Vendor          string
	MaxMemAllocSize uint64
	GlobalMemSize   uint64
}

func probeRuntimeAvailable() bool { return false }

func probeGPUDevices() ([]DeviceInfo, error) { return nil, nil }
