//go:build windows && gotorch_vulkan

package vulkan

import (
	"context"
	"encoding/binary"
	"fmt"
	"sync"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
)

// nativeBackendWindows adalah implementasi Vulkan fisik zero-CGO untuk
// Windows AMD64. Ia memuat vulkan-1.dll secara dinamis dan mengeksekusi modul
// SPIR-V pada perangkat nyata. Lifecycle buffer/memorinya ada di
// native_buffer_windows.go; dispatch compute di native_compute_windows.go.
type nativeBackendWindows struct {
	mu sync.Mutex

	props          deviceProps
	instance       uintptr
	physical       uintptr
	device         uintptr
	queue          uintptr
	queueFamily    uint32
	commandPool    uintptr
	descriptorPool uintptr
	fence          uintptr
	initialized    bool
	destroyed      bool

	// Pemilihan memory type. useStaging aktif hanya untuk GPU diskrit yang
	// punya memori device-local (VRAM) terpisah dari memori host-visible;
	// GPU unified/integrated memakai buffer host-visible coherent ter-map
	// langsung (tanpa staging) karena memorinya terpadu.
	deviceLocalType  uint32
	hostCoherentType uint32
	useStaging       bool

	// Buffer C-string disimpan sebagai field agar pointer yang diturunkan
	// darinya tetap valid selama umur backend (tidak dikoleksi GC).
	appNameBuf []byte
	engineBuf  []byte
	entryBuf   []byte

	pipelines map[string]*cachedPipeline

	// tracked mendaftar buffer yang masih hidup (bug-hunt 2026-12-20,
	// BUG-6): Destroy melepas semuanya sebelum device dihancurkan sesuai
	// spec Vulkan. Dilindungi mu yang sama dengan state lain.
	tracked map[*nativeBuffer]struct{}
}

type cachedPipeline struct {
	setLayout    uintptr
	layout       uintptr
	pipeline     uintptr
	bindingCount uint32
}

func newNativeBackend() nativeBackend {
	return &nativeBackendWindows{pipelines: map[string]*cachedPipeline{}}
}

func (b *nativeBackendWindows) Props() deviceProps {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.props
}

// Init membuat instance, memilih perangkat fisik dengan queue compute, membuat
// device/queue/command pool/descriptor pool/fence, dan memilih memory type
// host-visible coherent.
func (b *nativeBackendWindows) Init(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.initialized {
		return nil
	}
	if b.destroyed {
		return fmt.Errorf("%w: backend sudah dihancurkan", errs.ErrInvalidState)
	}
	if err := loadProcs(); err != nil {
		return err
	}
	b.appNameBuf, _ = cString("gotorch")
	b.engineBuf, _ = cString("gotorch-vulkan")
	b.entryBuf, _ = cString("main")

	if err := b.createInstance(); err != nil {
		return err
	}
	if err := b.selectPhysicalDevice(); err != nil {
		pVkDestroyInstance.Call(b.instance, 0)
		b.instance = 0
		return err
	}
	if err := b.createDeviceAndQueues(); err != nil {
		pVkDestroyInstance.Call(b.instance, 0)
		b.instance = 0
		return err
	}
	b.initialized = true
	return nil
}

func (b *nativeBackendWindows) createInstance() error {
	var app vkApplicationInfo
	app.SType = vkStructureTypeApplicationInfo
	_, app.PApplicationName = cStringField(b.appNameBuf)
	_, app.PEngineName = cStringField(b.engineBuf)
	app.ApiVersion = (1 << 22) | (1 << 12) // Vulkan 1.2
	var ci vkInstanceCreateInfo
	ci.SType = vkStructureTypeInstanceCreateInfo
	ci.PApplicationInfo = uintptr(unsafe.Pointer(&app))
	var inst uintptr
	r, _, _ := pVkCreateInstance.Call(uintptr(unsafe.Pointer(&ci)), 0, uintptr(unsafe.Pointer(&inst)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkCreateInstance", code)
	}
	b.instance = inst
	return nil
}

// cStringField menurunkan pointer dari buffer yang sudah disimpan sebagai
// field struct (tenaga kerja: buffer dijamin tetap hidup).
func cStringField(buf []byte) ([]byte, uintptr) {
	if len(buf) == 0 {
		return buf, 0
	}
	return buf, uintptr(unsafe.Pointer(&buf[0]))
}

func (b *nativeBackendWindows) selectPhysicalDevice() error {
	var count uint32
	r, _, _ := pVkEnumeratePhysicalDevices.Call(b.instance, uintptr(unsafe.Pointer(&count)), 0)
	if code := int32(r); code != vkSuccess {
		return resultError("vkEnumeratePhysicalDevices(count)", code)
	}
	if count == 0 || count > 64 {
		return fmt.Errorf("%w: jumlah perangkat fisik tidak wajar (%d)", errs.ErrUnsupportedBackend, count)
	}
	devs := make([]uintptr, count)
	r, _, _ = pVkEnumeratePhysicalDevices.Call(b.instance, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&devs[0])))
	if code := int32(r); code != vkSuccess {
		return resultError("vkEnumeratePhysicalDevices", code)
	}
	// Pilih perangkat pertama yang punya queue family compute.
	for _, dev := range devs {
		family, qcount, ok := b.computeQueueFamily(dev)
		if !ok {
			continue
		}
		b.physical = dev
		b.queueFamily = family
		b.readDeviceProps(dev, family, qcount)
		return nil
	}
	return fmt.Errorf("%w: tidak ada perangkat fisik dengan queue compute", errs.ErrUnsupportedBackend)
}

// computeQueueFamily menemukan queue family dengan dukungan compute. Fungsi
// query Vulkan ini diandalkan secara data-driven: jumlah family dan flag
// dibaca dari output, bukan dari kode returned yang tidak andal di beberapa
// driver. Kegagalan nyata menghasilkan data nol -> tidak ada family compute.
func (b *nativeBackendWindows) computeQueueFamily(dev uintptr) (uint32, uint32, bool) {
	var qcount uint32
	pVkGetPhysicalDeviceQueueFamilyProperties.Call(dev, uintptr(unsafe.Pointer(&qcount)), 0)
	if qcount == 0 || qcount > 16 {
		return 0, 0, false
	}
	buf := make([]byte, int(qcount)*24)
	pVkGetPhysicalDeviceQueueFamilyProperties.Call(dev, uintptr(unsafe.Pointer(&qcount)), uintptr(unsafe.Pointer(&buf[0])))
	if qcount == 0 || qcount > 16 || len(buf) < int(qcount)*24 {
		return 0, 0, false
	}
	for i := uint32(0); i < qcount; i++ {
		off := int(i) * 24
		flags := binary.LittleEndian.Uint32(buf[off : off+4])
		n := binary.LittleEndian.Uint32(buf[off+4 : off+8])
		if flags&vkQueueComputeBit != 0 && n > 0 {
			return i, n, true
		}
	}
	return 0, 0, false
}

func (b *nativeBackendWindows) readDeviceProps(dev uintptr, family, qcount uint32) {
	buf := make([]byte, 2048)
	// Data-driven: kode returned tidak andal di beberapa driver; kegagalan
	// nyata menghasilkan buffer nol (nama kosong) yang terdeteksi pemanggil.
	pVkGetPhysicalDeviceProperties.Call(dev, uintptr(unsafe.Pointer(&buf[0])))
	b.props.APIVersion = binary.LittleEndian.Uint32(buf[0:4])
	b.props.VendorID = binary.LittleEndian.Uint32(buf[8:12])
	b.props.DeviceID = binary.LittleEndian.Uint32(buf[12:16])
	b.props.DeviceType = binary.LittleEndian.Uint32(buf[16:20])
	nameLen := 0
	for nameLen < vkMaxPhysicalDeviceNameSize && buf[20+nameLen] != 0 {
		nameLen++
	}
	b.props.Name = string(buf[20 : 20+nameLen])
	b.props.QueueFamily = family
	b.props.QueueFamilyCount = qcount
	// Memindai memory properties untuk pemilihan tipe memori (unified vs diskrit).
	b.scanMemoryTypes(dev)
}

// scanMemoryTypes memindai memory properties perangkat sekali dan menetapkan
// memory type host-visible coherent (buffer unified / staging), memory type
// device-local non-host-visible (VRAM diskrit), serta flag useStaging.
// useStaging hanya true pada GPU diskrit dengan VRAM terpisah dari memori host;
// GPU unified/integrated memakai buffer host-visible coherent ter-map langsung.
// Data-driven: kode returned query tidak andal di beberapa driver.
func (b *nativeBackendWindows) scanMemoryTypes(dev uintptr) {
	const invalid = ^uint32(0)
	b.deviceLocalType = invalid
	b.hostCoherentType = invalid
	b.useStaging = false
	buf := make([]byte, 1024)
	pVkGetPhysicalDeviceMemoryProperties.Call(dev, uintptr(unsafe.Pointer(&buf[0])))
	count := binary.LittleEndian.Uint32(buf[0:4])
	if count == 0 || count > vkMaxMemoryTypes {
		b.props.MemoryTypeIndex = 0
		return
	}
	for i := uint32(0); i < count; i++ {
		off := 4 + int(i)*8
		flags := binary.LittleEndian.Uint32(buf[off : off+4])
		hostVisible := flags&vkMemoryPropertyHostVisible != 0
		coherent := flags&vkMemoryPropertyHostCoherent != 0
		deviceLocal := flags&vkMemoryPropertyDeviceLocal != 0
		if b.hostCoherentType == invalid && hostVisible && coherent {
			b.hostCoherentType = i
			b.props.MemoryTypeIndex = i
		}
		if b.deviceLocalType == invalid && deviceLocal && !hostVisible {
			b.deviceLocalType = i
		}
	}
	b.useStaging = b.props.DeviceType == vkPhysicalDeviceTypeDiscrete &&
		b.deviceLocalType != invalid && b.hostCoherentType != invalid
}

func (b *nativeBackendWindows) createDeviceAndQueues() error {
	var priorities [1]float32
	priorities[0] = 1.0
	var qci vkDeviceQueueCreateInfo
	qci.SType = vkStructureTypeDeviceQueueCreateInfo
	qci.QueueFamilyIndex = b.queueFamily
	qci.QueueCount = 1
	qci.PQueuePriorities = uintptr(unsafe.Pointer(&priorities[0]))
	var dci vkDeviceCreateInfo
	dci.SType = vkStructureTypeDeviceCreateInfo
	dci.QueueCreateInfoCount = 1
	dci.PQueueCreateInfos = uintptr(unsafe.Pointer(&qci))
	var dev uintptr
	r, _, _ := pVkCreateDevice.Call(b.physical, uintptr(unsafe.Pointer(&dci)), 0, uintptr(unsafe.Pointer(&dev)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkCreateDevice", code)
	}
	b.device = dev
	// vkGetDeviceQueue bertip void: tidak ada VkResult. Validasi handle keluaran.
	pVkGetDeviceQueue.Call(b.device, uintptr(b.queueFamily), 0, uintptr(unsafe.Pointer(&b.queue)))
	if b.queue == 0 {
		pVkDestroyDevice.Call(b.device, 0)
		b.device = 0
		return fmt.Errorf("%w: vkGetDeviceQueue menghasilkan handle queue nol", errs.ErrUnsupportedBackend)
	}
	// Command pool.
	var cpci vkCommandPoolCreateInfo
	cpci.SType = vkStructureTypeCommandPoolCreateInfo
	cpci.Flags = vkCommandPoolCreateResetCB
	cpci.QueueFamilyIndex = b.queueFamily
	r, _, _ = pVkCreateCommandPool.Call(b.device, uintptr(unsafe.Pointer(&cpci)), 0, uintptr(unsafe.Pointer(&b.commandPool)))
	if code := int32(r); code != vkSuccess {
		b.cleanupDevice()
		return resultError("vkCreateCommandPool", code)
	}
	// Descriptor pool: cukup untuk beberapa set dengan <=16 storage buffer.
	if err := b.createDescriptorPool(); err != nil {
		b.cleanupDevice()
		return err
	}
	// Fence (unsignaled).
	var fci vkFenceCreateInfo
	fci.SType = vkStructureTypeFenceCreateInfo
	r, _, _ = pVkCreateFence.Call(b.device, uintptr(unsafe.Pointer(&fci)), 0, uintptr(unsafe.Pointer(&b.fence)))
	if code := int32(r); code != vkSuccess {
		b.cleanupDevice()
		return resultError("vkCreateFence", code)
	}
	return nil
}

func (b *nativeBackendWindows) createDescriptorPool() error {
	// VkDescriptorPoolSize { type uint32, count uint32 }.
	poolSize := []uint32{vkDescriptorTypeStorageBuffer, 64}
	var pci vkDescriptorPoolCreateInfo
	pci.SType = vkStructureTypeDescriptorPoolCreateInfo
	pci.MaxSets = 8
	pci.PoolSizeCount = 1
	pci.PPoolSizes = uintptr(unsafe.Pointer(&poolSize[0]))
	r, _, _ := pVkCreateDescriptorPool.Call(b.device, uintptr(unsafe.Pointer(&pci)), 0, uintptr(unsafe.Pointer(&b.descriptorPool)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkCreateDescriptorPool", code)
	}
	return nil
}

// vkDescriptorPoolCreateInfo adalah layout VkDescriptorPoolCreateInfo.
type vkDescriptorPoolCreateInfo struct {
	SType         uint32
	PNext         uintptr
	Flags         uint32
	MaxSets       uint32
	PoolSizeCount uint32
	PPoolSizes    uintptr
}

func (b *nativeBackendWindows) cleanupDevice() {
	if b.descriptorPool != 0 {
		pVkDestroyDescriptorPool.Call(b.device, b.descriptorPool, 0)
		b.descriptorPool = 0
	}
	if b.fence != 0 {
		pVkDestroyFence.Call(b.device, b.fence, 0)
		b.fence = 0
	}
	if b.commandPool != 0 {
		pVkDestroyCommandPool.Call(b.device, b.commandPool, 0)
		b.commandPool = 0
	}
	if b.device != 0 {
		pVkDestroyDevice.Call(b.device, 0)
		b.device = 0
	}
}

func (b *nativeBackendWindows) Destroy() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.destroyed {
		return
	}
	b.destroyed = true
	// BUG-6 fix: lepaskan seluruh buffer yang masih hidup sebelum device
	// dihancurkan (spec Vulkan: resource device harus musnah lebih dulu).
	b.freeAllTrackedLocked()
	for _, cp := range b.pipelines {
		if cp.pipeline != 0 {
			pVkDestroyPipeline.Call(b.device, cp.pipeline, 0)
		}
		if cp.layout != 0 {
			pVkDestroyPipelineLayout.Call(b.device, cp.layout, 0)
		}
		if cp.setLayout != 0 {
			pVkDestroyDescriptorSetLayout.Call(b.device, cp.setLayout, 0)
		}
	}
	b.pipelines = map[string]*cachedPipeline{}
	if b.device != 0 {
		if b.fence != 0 {
			pVkDestroyFence.Call(b.device, b.fence, 0)
		}
		// BUG-4 fix: nolkan setiap handle setelah dihancurkan agar panggilan
		// basi (Synchronize/stream/event setelah Close) jatuh ke guard
		// handle-nol yang bersih, bukan memakai objek driver yang sudah free.
		b.fence = 0
		if b.descriptorPool != 0 {
			pVkDestroyDescriptorPool.Call(b.device, b.descriptorPool, 0)
		}
		b.descriptorPool = 0
		if b.commandPool != 0 {
			pVkDestroyCommandPool.Call(b.device, b.commandPool, 0)
		}
		b.commandPool = 0
		pVkDestroyDevice.Call(b.device, 0)
		b.device = 0
	}
	b.queue = 0
	if b.instance != 0 {
		pVkDestroyInstance.Call(b.instance, 0)
		b.instance = 0
	}
	b.initialized = false
}
