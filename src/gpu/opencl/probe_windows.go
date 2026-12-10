//go:build windows

package opencl

import (
	"fmt"
	"syscall"
	"unsafe"
)

var (
	openclDLL           = syscall.NewLazyDLL("OpenCL.dll")
	procGetPlatformIDs  = openclDLL.NewProc("clGetPlatformIDs")
	procGetPlatformInfo = openclDLL.NewProc("clGetPlatformInfo")
	procGetDeviceIDs    = openclDLL.NewProc("clGetDeviceIDs")
	procGetDeviceInfo   = openclDLL.NewProc("clGetDeviceInfo")
)

const (
	clSuccess           = 0
	clPlatformName      = 0x0902
	clPlatformVendor    = 0x0903
	clDeviceTypeGPU     = 1 << 2
	clDeviceName        = 0x102B
	clDeviceVendor      = 0x102C
	clDeviceMaxMemAlloc = 0x1010
	clDeviceGlobalMem   = 0x101F

	// Batas wajar terhadap ICD yang rusak/bermusuhan: count dan ukuran
	// string dari driver tidak pernah dialokasikan begitu saja.
	maxOpenCLPlatforms          = 1024
	maxOpenCLDevicesPerPlatform = 4096
	maxOpenCLStringSize         = 1 << 20
)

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

func probeRuntimeAvailable() bool {
	return procGetPlatformIDs.Find() == nil
}

func probePlatforms() ([]PlatformInfo, []uintptr, error) {
	if err := procGetPlatformIDs.Find(); err != nil {
		return nil, nil, fmt.Errorf("OpenCL runtime not available: %w", err)
	}
	var num uint32
	r, _, _ := procGetPlatformIDs.Call(0, 0, uintptr(unsafe.Pointer(&num)))
	if int32(r) != clSuccess || num == 0 {
		return nil, nil, nil
	}
	if num > maxOpenCLPlatforms {
		return nil, nil, fmt.Errorf("clGetPlatformIDs reported unreasonable platform count %d", num)
	}
	ids := make([]uintptr, num)
	r, _, _ = procGetPlatformIDs.Call(uintptr(num), uintptr(unsafe.Pointer(&ids[0])), 0)
	if int32(r) != clSuccess {
		return nil, nil, fmt.Errorf("clGetPlatformIDs: %d", int32(r))
	}
	out := make([]PlatformInfo, 0, len(ids))
	for _, id := range ids {
		out = append(out, PlatformInfo{Name: getPlatformString(id, clPlatformName), Vendor: getPlatformString(id, clPlatformVendor)})
	}
	return out, ids, nil
}

func probeGPUDevices() ([]DeviceInfo, error) {
	platforms, ids, err := probePlatforms()
	if err != nil || len(ids) == 0 {
		return nil, err
	}
	var devices []DeviceInfo
	for i, pid := range ids {
		var num uint32
		r, _, _ := procGetDeviceIDs.Call(pid, uintptr(clDeviceTypeGPU), 0, 0, uintptr(unsafe.Pointer(&num)))
		if int32(r) != clSuccess || num == 0 {
			continue
		}
		if num > maxOpenCLDevicesPerPlatform {
			return nil, fmt.Errorf("clGetDeviceIDs reported unreasonable device count %d", num)
		}
		dids := make([]uintptr, num)
		r, _, _ = procGetDeviceIDs.Call(pid, uintptr(clDeviceTypeGPU), uintptr(num), uintptr(unsafe.Pointer(&dids[0])), 0)
		if int32(r) != clSuccess {
			continue
		}
		for _, did := range dids {
			devices = append(devices, DeviceInfo{
				Platform:        platforms[i],
				Name:            getDeviceString(did, clDeviceName),
				Vendor:          getDeviceString(did, clDeviceVendor),
				MaxMemAllocSize: getDeviceUint64(did, clDeviceMaxMemAlloc),
				GlobalMemSize:   getDeviceUint64(did, clDeviceGlobalMem),
			})
		}
	}
	return devices, nil
}

func getPlatformString(id uintptr, param uint32) string {
	var size uintptr
	r, _, _ := procGetPlatformInfo.Call(id, uintptr(param), 0, 0, uintptr(unsafe.Pointer(&size)))
	if int32(r) != clSuccess || size == 0 || size > maxOpenCLStringSize {
		return ""
	}
	buf := make([]byte, size)
	r, _, _ = procGetPlatformInfo.Call(id, uintptr(param), size, uintptr(unsafe.Pointer(&buf[0])), 0)
	if int32(r) != clSuccess {
		return ""
	}
	if n := len(buf); n > 0 && buf[n-1] == 0 {
		buf = buf[:n-1]
	}
	return string(buf)
}

func getDeviceString(id uintptr, param uint32) string {
	var size uintptr
	r, _, _ := procGetDeviceInfo.Call(id, uintptr(param), 0, 0, uintptr(unsafe.Pointer(&size)))
	if int32(r) != clSuccess || size == 0 || size > maxOpenCLStringSize {
		return ""
	}
	buf := make([]byte, size)
	r, _, _ = procGetDeviceInfo.Call(id, uintptr(param), size, uintptr(unsafe.Pointer(&buf[0])), 0)
	if int32(r) != clSuccess {
		return ""
	}
	if n := len(buf); n > 0 && buf[n-1] == 0 {
		buf = buf[:n-1]
	}
	return string(buf)
}

func getDeviceUint64(id uintptr, param uint32) uint64 {
	var v uint64
	r, _, _ := procGetDeviceInfo.Call(id, uintptr(param), unsafe.Sizeof(v), uintptr(unsafe.Pointer(&v)), 0)
	if int32(r) != clSuccess {
		return 0
	}
	return v
}
