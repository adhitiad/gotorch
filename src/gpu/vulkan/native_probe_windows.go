//go:build windows && gotorch_vulkan

package vulkan

import (
	"encoding/binary"
	"runtime"
	"unsafe"
)

// probeAvailable melakukan deteksi ringan tanpa mempertahankan resource: memuat
// loader, membuat instance sementara, dan memeriksa apakah ada perangkat
// fisik dengan queue compute. Hasilnya adalah bukti deteksi runtime, bukan
// bukti eksekusi kernel.
func probeAvailable() bool {
	if loadProcs() != nil {
		return false
	}
	appBuf, appName := cString("gotorch-probe")
	engBuf, engName := cString("gotorch")
	var app vkApplicationInfo
	app.SType = vkStructureTypeApplicationInfo
	app.PApplicationName = appName
	app.PEngineName = engName
	app.ApiVersion = (1 << 22) | (1 << 12)
	var ci vkInstanceCreateInfo
	ci.SType = vkStructureTypeInstanceCreateInfo
	ci.PApplicationInfo = uintptr(unsafe.Pointer(&app))
	var inst uintptr
	r, _, _ := pVkCreateInstance.Call(uintptr(unsafe.Pointer(&ci)), 0, uintptr(unsafe.Pointer(&inst)))
	runtime.KeepAlive(appBuf)
	runtime.KeepAlive(engBuf)
	if int32(r) != vkSuccess || inst == 0 {
		return false
	}
	defer pVkDestroyInstance.Call(inst, 0)
	var count uint32
	r, _, _ = pVkEnumeratePhysicalDevices.Call(inst, uintptr(unsafe.Pointer(&count)), 0)
	if int32(r) != vkSuccess || count == 0 || count > 64 {
		return false
	}
	devs := make([]uintptr, count)
	r, _, _ = pVkEnumeratePhysicalDevices.Call(inst, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&devs[0])))
	if int32(r) != vkSuccess {
		return false
	}
	for _, dev := range devs {
		var qcount uint32
		pVkGetPhysicalDeviceQueueFamilyProperties.Call(dev, uintptr(unsafe.Pointer(&qcount)), 0)
		if qcount == 0 || qcount > 16 {
			continue
		}
		buf := make([]byte, int(qcount)*24)
		pVkGetPhysicalDeviceQueueFamilyProperties.Call(dev, uintptr(unsafe.Pointer(&qcount)), uintptr(unsafe.Pointer(&buf[0])))
		if qcount == 0 || qcount > 16 || len(buf) < int(qcount)*24 {
			continue
		}
		for i := uint32(0); i < qcount; i++ {
			off := int(i) * 24
			if binary.LittleEndian.Uint32(buf[off:off+4])&vkQueueComputeBit != 0 &&
				binary.LittleEndian.Uint32(buf[off+4:off+8]) > 0 {
				return true
			}
		}
	}
	return false
}
