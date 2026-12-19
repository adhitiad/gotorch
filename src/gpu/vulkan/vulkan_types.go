// Package vulkan menyediakan runtime compute Vulkan fisik zero-CGO untuk
// Windows AMD64. Runtime ini memuat vulkan-1.dll secara dinamis (syscall),
// mengeksekusi modul SPIR-V yang dihasilkan src/gpu/shader pada perangkat
// nyata, dan exposes kontrak gpu.Runtime. Di luar Windows+build tag
// gotorch_vulkan, paket ini menyediakan stub yang melaporkan Available() false
// dan menolak eksekusi dengan ErrUnsupportedBackend secara eksplisit.
//
// Runtime ini tidak mengklaim dukungan fisik tanpa bukti eksekusi hardware;
// klaim tersebut hanya berasal dari tes hardware-gated di paket ini.
package vulkan

import (
	"fmt"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
)

// Kode VkResult yang relevan untuk alur compute.
const (
	vkSuccess                  = 0
	vkNotReady                 = 1
	vkTimeout                  = 2
	vkErrorOutOfHostMemory     = -1
	vkErrorOutOfDeviceMemory   = -2
	vkErrorInitializationFail  = -3
	vkErrorDeviceLost          = -4
	vkErrorExtensionNotPresent = -7
	vkErrorFeatureNotPresent   = -8
	vkErrorIncompatibleDriver  = -9
	vkErrorTooManyObjects      = -10
	vkErrorUnknown             = -13
)

// VkStructureType untuk struct create-info yang dikirim ke driver.
const (
	vkStructureTypeApplicationInfo           = 0
	vkStructureTypeInstanceCreateInfo        = 1
	vkStructureTypeDeviceQueueCreateInfo     = 2
	vkStructureTypeDeviceCreateInfo          = 3
	vkStructureTypeSubmitInfo                = 4
	vkStructureTypeMemoryAllocateInfo        = 5
	vkStructureTypeFenceCreateInfo           = 8
	vkStructureTypeBufferCreateInfo          = 12
	vkStructureTypeShaderModuleCreateInfo    = 16
	vkStructureTypePipelineShaderStageInfo   = 18
	vkStructureTypeComputePipelineCreateInfo = 29
	vkStructureTypePipelineLayoutCreateInfo  = 30
	vkStructureTypeDescriptorSetLayoutInfo   = 32
	vkStructureTypeDescriptorPoolCreateInfo  = 33
	vkStructureTypeDescriptorSetAllocate     = 34
	vkStructureTypeWriteDescriptorSet        = 35
	vkStructureTypeCommandPoolCreateInfo     = 39
	vkStructureTypeCommandBufferAllocInfo    = 40
	vkStructureTypeCommandBufferBeginInfo    = 42
)

// Flag/enum Vulkan yang dipakai runtime compute.
const (
	vkDescriptorTypeStorageBuffer = 7

	vkShaderStageCompute = 0x00000020

	vkQueueComputeBit = 0x00000002

	vkMemoryPropertyDeviceLocal  = 0x00000001
	vkMemoryPropertyHostVisible  = 0x00000002
	vkMemoryPropertyHostCoherent = 0x00000004
	vkMemoryPropertyHostCached   = 0x00000008

	vkBufferUsageTransferSrc = 0x00000001
	vkBufferUsageTransferDst = 0x00000002
	vkBufferUsageStorage     = 0x00000020

	vkPipelineBindPointCompute = 1

	vkCommandBufferLevelPrimary = 0
	vkCommandBufferUsageOneTime = 0x00000001
	vkCommandPoolCreateResetCB  = 0x00000002

	vkSharingModeExclusive = 0

	vkPhysicalDeviceTypeIntegrated = 1
	vkPhysicalDeviceTypeDiscrete   = 2

	vkWholeSize = ^uint64(0)
)

const (
	vkMaxMemoryTypes            = 32
	vkMaxPhysicalDeviceNameSize = 256
)

// Struktur ABI yang dikirim ke driver Vulkan. Urutan field dan tipe mengikuti
// vulkan_core.h; alignment Go pada amd64 sama dengan C untuk field ini.
// Handle/pointer direpresentasikan sebagai uintptr (8 byte pada amd64).

type vkApplicationInfo struct {
	SType              uint32
	PNext              uintptr
	PApplicationName   uintptr
	ApplicationVersion uint32
	PEngineName        uintptr
	EngineVersion      uint32
	ApiVersion         uint32
}

type vkInstanceCreateInfo struct {
	SType                   uint32
	PNext                   uintptr
	Flags                   uint32
	PApplicationInfo        uintptr
	EnabledLayerCount       uint32
	PpEnabledLayerNames     uintptr
	EnabledExtensionCount   uint32
	PpEnabledExtensionNames uintptr
}

type vkDeviceQueueCreateInfo struct {
	SType            uint32
	PNext            uintptr
	Flags            uint32
	QueueFamilyIndex uint32
	QueueCount       uint32
	PQueuePriorities uintptr
}

type vkDeviceCreateInfo struct {
	SType                   uint32
	PNext                   uintptr
	Flags                   uint32
	QueueCreateInfoCount    uint32
	PQueueCreateInfos       uintptr
	EnabledLayerCount       uint32
	PpEnabledLayerNames     uintptr
	EnabledExtensionCount   uint32
	PpEnabledExtensionNames uintptr
	PEnabledFeatures        uintptr
}

type vkMemoryAllocateInfo struct {
	SType           uint32
	PNext           uintptr
	AllocationSize  uint64
	MemoryTypeIndex uint32
}

type vkBufferCreateInfo struct {
	SType                 uint32
	PNext                 uintptr
	Flags                 uint32
	Size                  uint64
	Usage                 uint32
	SharingMode           uint32
	QueueFamilyIndexCount uint32
	PQueueFamilyIndices   uintptr
}

type vkMemoryRequirements struct {
	Size           uint64
	Alignment      uint64
	MemoryTypeBits uint32
}

// vkBufferCopy adalah layout VkBufferCopy untuk vkCmdCopyBuffer (region).
type vkBufferCopy struct {
	SrcOffset uint64
	DstOffset uint64
	Size      uint64
}

type vkShaderModuleCreateInfo struct {
	SType    uint32
	PNext    uintptr
	Flags    uint32
	CodeSize uint64
	PCode    uintptr
}

type vkDescriptorSetLayoutBinding struct {
	Binding            uint32
	DescriptorType     uint32
	DescriptorCount    uint32
	StageFlags         uint32
	PImmutableSamplers uintptr
}

type vkDescriptorSetLayoutCreateInfo struct {
	SType        uint32
	PNext        uintptr
	Flags        uint32
	BindingCount uint32
	PBindings    uintptr
}

type vkDescriptorBufferInfo struct {
	Buffer uintptr
	Offset uint64
	Range  uint64
}

type vkWriteDescriptorSet struct {
	SType            uint32
	PNext            uintptr
	DstSet           uintptr
	DstBinding       uint32
	DstArrayElement  uint32
	DescriptorCount  uint32
	DescriptorType   uint32
	PImageInfo       uintptr
	PBufferInfo      uintptr
	PTexelBufferView uintptr
}

type vkDescriptorSetAllocateInfo struct {
	SType              uint32
	PNext              uintptr
	DescriptorPool     uintptr
	DescriptorSetCount uint32
	PSetLayouts        uintptr
}

type vkPipelineShaderStageCreateInfo struct {
	SType               uint32
	PNext               uintptr
	Flags               uint32
	Stage               uint32
	Module              uintptr
	PName               uintptr
	PSpecializationInfo uintptr
}

type vkComputePipelineCreateInfo struct {
	SType              uint32
	PNext              uintptr
	Flags              uint32
	Stage              vkPipelineShaderStageCreateInfo
	Layout             uintptr
	BasePipelineHandle uintptr
	BasePipelineIndex  int32
}

type vkPipelineLayoutCreateInfo struct {
	SType                  uint32
	PNext                  uintptr
	Flags                  uint32
	SetLayoutCount         uint32
	PSetLayouts            uintptr
	PushConstantRangeCount uint32
	PPushConstantRanges    uintptr
}

type vkCommandPoolCreateInfo struct {
	SType            uint32
	PNext            uintptr
	Flags            uint32
	QueueFamilyIndex uint32
}

type vkCommandBufferAllocateInfo struct {
	SType              uint32
	PNext              uintptr
	CommandPool        uintptr
	Level              uint32
	CommandBufferCount uint32
}

type vkCommandBufferBeginInfo struct {
	SType            uint32
	PNext            uintptr
	Flags            uint32
	PInheritanceInfo uintptr
}

type vkSubmitInfo struct {
	SType                uint32
	PNext                uintptr
	WaitSemaphoreCount   uint32
	PWaitSemaphores      uintptr
	PWaitDstStageMask    uintptr
	CommandBufferCount   uint32
	PCommandBuffers      uintptr
	SignalSemaphoreCount uint32
	PSignalSemaphores    uintptr
}

type vkFenceCreateInfo struct {
	SType uint32
	PNext uintptr
	Flags uint32
}

// cString mengembalikan buffer NUL-terminated beserta pointer-nya. Pemanggil
// wajib menahan slice hasil (mis. sebagai field struct backend) agar pointer
// tetap valid selama pemanggilan driver; jangan menyimpan uintptr tanpa
// menahan buffer asalnya.
func cString(s string) ([]byte, uintptr) {
	b := make([]byte, len(s)+1)
	copy(b, s)
	if len(b) == 0 {
		return b, 0
	}
	return b, uintptr(unsafe.Pointer(&b[0]))
}

// resultError memetakan kode VkResult menjadi error Go yang deskriptif.
func resultError(op string, code int32) error {
	if code == vkSuccess {
		return nil
	}
	var reason string
	switch code {
	case vkErrorOutOfHostMemory:
		reason = "out of host memory"
	case vkErrorOutOfDeviceMemory:
		reason = "out of device memory"
	case vkErrorInitializationFail:
		reason = "initialization failed"
	case vkErrorDeviceLost:
		reason = "device lost"
	case vkErrorExtensionNotPresent:
		reason = "extension not present"
	case vkErrorFeatureNotPresent:
		reason = "feature not present"
	case vkErrorIncompatibleDriver:
		reason = "incompatible driver"
	case vkErrorTooManyObjects:
		reason = "too many objects"
	case vkErrorUnknown:
		reason = "unknown error"
	case vkNotReady:
		reason = "not ready"
	case vkTimeout:
		reason = "timeout"
	default:
		reason = fmt.Sprintf("vk result %d", code)
	}
	return fmt.Errorf("%w: %s: %s", errs.ErrUnsupportedBackend, op, reason)
}

// errUnsupportedBackendOp melaporkan bahwa operasi fisik tidak tersedia pada
// platform/build tag aktif (stub), secara eksplisit tanpa klaim hardware.
func errUnsupportedBackendOp(op string) error {
	return fmt.Errorf("%w: vulkan physical backend %s unavailable on this platform/build tag", errs.ErrUnsupportedBackend, op)
}

// deviceProps adalah ringkasan perangkat fisik yang dibaca saat init.
type deviceProps struct {
	Name                    string
	APIVersion              uint32
	VendorID                uint32
	DeviceID                uint32
	DeviceType              uint32
	QueueFamily             uint32
	QueueFamilyCount        uint32
	MemoryTypeIndex         uint32
	MaxWorkgroupSize        [3]uint32
	MaxWorkgroupInvocations uint32
	MaxSharedMemory         uint32
}
