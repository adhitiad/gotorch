//go:build windows && gotorch_vulkan

package vulkan

import (
	"context"
	"encoding/binary"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
)

// File ini memisahkan lifecycle buffer/memorinya dari native_windows.go
// (instance/device/queue) agar setiap file tetap ringkas. Ia menangani dua mode
// backing: host-visible coherent ter-map (GPU unified) dan device-local +
// staging via vkCmdCopyBuffer (GPU diskrit).

const invalidMemoryType = ^uint32(0)

// AllocBuffer mengalokasikan buffer device sesuai mode memori perangkat.
func (b *nativeBackendWindows) AllocBuffer(ctx context.Context, size int64) (*nativeBuffer, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.initialized || b.destroyed {
		return nil, fmt.Errorf("%w: backend belum terinisialisasi", errs.ErrInvalidState)
	}
	if size <= 0 || size > 1<<34 {
		return nil, fmt.Errorf("%w: ukuran buffer %d tidak valid", errs.ErrInvalidArgument, size)
	}
	if b.useStaging {
		// Buffer compute di VRAM (device-local, tidak ter-map host).
		buf, mem, _, err := b.allocOneBuffer(size, true, false)
		if err != nil {
			return nil, err
		}
		// Staging host-visible coherent untuk transfer host<->device.
		sbuf, smem, sdata, err := b.allocOneBuffer(size, false, true)
		if err != nil {
			b.freeUnmapped(buf, mem)
			return nil, err
		}
		nb := &nativeBuffer{
			Buffer: buf, Memory: mem, Size: size, deviceLocal: true,
			stagingBuf: sbuf, stagingMem: smem, stagingData: sdata,
		}
		// BUG-6 fix: daftarkan agar Destroy melepas buffer yang masih hidup.
		b.trackLocked(nb)
		return nb, nil
	}
	// GPU unified/integrated: buffer host-visible coherent ter-map langsung.
	buf, mem, data, err := b.allocOneBuffer(size, false, true)
	if err != nil {
		return nil, err
	}
	nb := &nativeBuffer{Buffer: buf, Memory: mem, Data: data, Size: size}
	b.trackLocked(nb)
	return nb, nil
}

// allocOneBuffer membuat VkBuffer, mengikatnya ke memori tipe terpilih, dan
// (opsional) memetakan ke host. wantDeviceLocal memilih memori device-local;
// wantMap memetakan memori (hanya valid untuk memori host-visible).
func (b *nativeBackendWindows) allocOneBuffer(size int64, wantDeviceLocal, wantMap bool) (buf, mem uintptr, data []byte, err error) {
	var bci vkBufferCreateInfo
	bci.SType = vkStructureTypeBufferCreateInfo
	bci.Size = uint64(size)
	bci.Usage = vkBufferUsageStorage | vkBufferUsageTransferSrc | vkBufferUsageTransferDst
	bci.SharingMode = vkSharingModeExclusive
	r, _, _ := pVkCreateBuffer.Call(b.device, uintptr(unsafe.Pointer(&bci)), 0, uintptr(unsafe.Pointer(&buf)))
	if code := int32(r); code != vkSuccess {
		return 0, 0, nil, resultError("vkCreateBuffer", code)
	}
	var req vkMemoryRequirements
	pVkGetBufferMemoryRequirements.Call(b.device, buf, uintptr(unsafe.Pointer(&req)))
	if req.Size == 0 || req.Alignment == 0 || req.Alignment > 1<<28 {
		pVkDestroyBuffer.Call(b.device, buf, 0)
		return 0, 0, nil, fmt.Errorf("%w: memory requirements tidak valid (size=%d align=%d)", errs.ErrUnsupportedBackend, req.Size, req.Alignment)
	}
	memType := b.pickMemoryType(req.MemoryTypeBits, wantDeviceLocal)
	if memType == invalidMemoryType {
		pVkDestroyBuffer.Call(b.device, buf, 0)
		return 0, 0, nil, fmt.Errorf("%w: tidak ada memory type cocok (deviceLocal=%v)", errs.ErrUnsupportedBackend, wantDeviceLocal)
	}
	allocSize := alignUp(uint64(size), req.Alignment)
	var mai vkMemoryAllocateInfo
	mai.SType = vkStructureTypeMemoryAllocateInfo
	mai.AllocationSize = allocSize
	mai.MemoryTypeIndex = memType
	r, _, _ = pVkAllocateMemory.Call(b.device, uintptr(unsafe.Pointer(&mai)), 0, uintptr(unsafe.Pointer(&mem)))
	if code := int32(r); code != vkSuccess {
		pVkDestroyBuffer.Call(b.device, buf, 0)
		return 0, 0, nil, resultError("vkAllocateMemory", code)
	}
	r, _, _ = pVkBindBufferMemory.Call(b.device, buf, mem, 0)
	if code := int32(r); code != vkSuccess {
		pVkFreeMemory.Call(b.device, mem, 0)
		pVkDestroyBuffer.Call(b.device, buf, 0)
		return 0, 0, nil, resultError("vkBindBufferMemory", code)
	}
	if wantMap {
		var mapped uintptr
		r, _, _ = pVkMapMemory.Call(b.device, mem, 0, uintptr(vkWholeSize), 0, uintptr(unsafe.Pointer(&mapped)))
		if code := int32(r); code != vkSuccess {
			pVkFreeMemory.Call(b.device, mem, 0)
			pVkDestroyBuffer.Call(b.device, buf, 0)
			return 0, 0, nil, resultError("vkMapMemory", code)
		}
		data = unsafe.Slice((*byte)(uintptrToPointer(mapped)), size)
		runtime.KeepAlive(data)
	}
	return buf, mem, data, nil
}

func (b *nativeBackendWindows) freeUnmapped(buf, mem uintptr) {
	if mem != 0 {
		pVkFreeMemory.Call(b.device, mem, 0)
	}
	if buf != 0 {
		pVkDestroyBuffer.Call(b.device, buf, 0)
	}
}

// uintptrToPointer mengonversi alamat external (hasil syscall Vulkan) menjadi
// unsafe.Pointer melalui reinterpretasi memori variabel lokal, sehingga aman
// untuk memori device yang tidak dikelola GC dan lolos pemeriksaan go vet.
// Pola yang sama dipakai src/storage/mmap_windows.go.
func uintptrToPointer(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

// pickMemoryType memilih memory type dari bitmask requirements. Ia memprioritaskan
// tipe yang terdeteksi saat init (deviceLocalType/hostCoherentType) bila ada di
// bitmask, lalu fallback ke tipe pertama yang cocok. Data-driven.
func (b *nativeBackendWindows) pickMemoryType(bits uint32, wantDeviceLocal bool) uint32 {
	buf := make([]byte, 1024)
	pVkGetPhysicalDeviceMemoryProperties.Call(b.physical, uintptr(unsafe.Pointer(&buf[0])))
	count := binary.LittleEndian.Uint32(buf[0:4])
	if count == 0 || count > vkMaxMemoryTypes {
		return invalidMemoryType
	}
	prefer := invalidMemoryType
	if wantDeviceLocal {
		prefer = b.deviceLocalType
	} else {
		prefer = b.hostCoherentType
	}
	for i := uint32(0); i < count; i++ {
		if bits&(1<<i) != 0 && i == prefer {
			return i
		}
	}
	for i := uint32(0); i < count; i++ {
		if bits&(1<<i) == 0 {
			continue
		}
		off := 4 + int(i)*8
		flags := binary.LittleEndian.Uint32(buf[off : off+4])
		if wantDeviceLocal {
			if flags&vkMemoryPropertyDeviceLocal != 0 {
				return i
			}
		} else if flags&vkMemoryPropertyHostVisible != 0 && flags&vkMemoryPropertyHostCoherent != 0 {
			return i
		}
	}
	return invalidMemoryType
}

func alignUp(v, alignment uint64) uint64 {
	if alignment <= 1 {
		return v
	}
	return (v + alignment - 1) / alignment * alignment
}

// bufferWriteRange menyalin len(p) byte dari p ke buffer pada offset off.
func (b *nativeBackendWindows) bufferWriteRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) error {
	if nb == nil {
		return fmt.Errorf("%w: nil buffer", errs.ErrInvalidArgument)
	}
	if off < 0 || off > nb.Size || int64(len(p)) > nb.Size-off {
		return fmt.Errorf("%w: rentang tulis [%d,%d) di luar buffer %d", errs.ErrOutOfBounds, off, off+int64(len(p)), nb.Size)
	}
	n := int64(len(p))
	if nb.deviceLocal {
		copy(nb.stagingData[off:off+n], p)
		return b.copyBufferRegion(ctx, nb.stagingBuf, nb.Buffer, uint64(off), uint64(off), uint64(n))
	}
	if err := b.Synchronize(ctx); err != nil {
		return err
	}
	copy(nb.Data[off:off+n], p)
	return nil
}

// bufferReadRange menyalin buffer pada offset off ke p dan mengembalikan jumlah
// byte yang disalin.
func (b *nativeBackendWindows) bufferReadRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) (int, error) {
	if nb == nil {
		return 0, fmt.Errorf("%w: nil buffer", errs.ErrInvalidArgument)
	}
	if off < 0 || off > nb.Size || int64(len(p)) > nb.Size-off {
		return 0, fmt.Errorf("%w: rentang baca [%d,%d) di luar buffer %d", errs.ErrOutOfBounds, off, off+int64(len(p)), nb.Size)
	}
	n := int64(len(p))
	if nb.deviceLocal {
		if err := b.copyBufferRegion(ctx, nb.Buffer, nb.stagingBuf, uint64(off), uint64(off), uint64(n)); err != nil {
			return 0, err
		}
		copy(p, nb.stagingData[off:off+n])
		return len(p), nil
	}
	if err := b.Synchronize(ctx); err != nil {
		return 0, err
	}
	return copy(p, nb.Data[off:off+n]), nil
}

// copyBufferRegion merekam vkCmdCopyBuffer(src->dst) dalam command buffer,
// submit dengan fence, dan menunggu penyelesaiannya sebelum kembali.
func (b *nativeBackendWindows) copyBufferRegion(ctx context.Context, srcBuf, dstBuf uintptr, srcOff, dstOff, size uint64) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.device == 0 || b.commandPool == 0 || b.queue == 0 {
		return fmt.Errorf("%w: backend belum terinisialisasi", errs.ErrInvalidState)
	}
	var cbai vkCommandBufferAllocateInfo
	cbai.SType = vkStructureTypeCommandBufferAllocInfo
	cbai.CommandPool = b.commandPool
	cbai.Level = vkCommandBufferLevelPrimary
	cbai.CommandBufferCount = 1
	var cb uintptr
	r, _, _ := pVkAllocateCommandBuffers.Call(b.device, uintptr(unsafe.Pointer(&cbai)), 0, uintptr(unsafe.Pointer(&cb)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkAllocateCommandBuffers", code)
	}
	defer pVkFreeCommandBuffers.Call(b.device, b.commandPool, 1, uintptr(unsafe.Pointer(&cb)))

	var bbi vkCommandBufferBeginInfo
	bbi.SType = vkStructureTypeCommandBufferBeginInfo
	bbi.Flags = vkCommandBufferUsageOneTime
	r, _, _ = pVkBeginCommandBuffer.Call(cb, uintptr(unsafe.Pointer(&bbi)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkBeginCommandBuffer", code)
	}
	region := vkBufferCopy{SrcOffset: srcOff, DstOffset: dstOff, Size: size}
	pVkCmdCopyBuffer.Call(cb, srcBuf, dstBuf, 1, uintptr(unsafe.Pointer(&region)))
	r, _, _ = pVkEndCommandBuffer.Call(cb)
	if code := int32(r); code != vkSuccess {
		return resultError("vkEndCommandBuffer", code)
	}

	var cbs [1]uintptr
	cbs[0] = cb
	var si vkSubmitInfo
	si.SType = vkStructureTypeSubmitInfo
	si.CommandBufferCount = 1
	si.PCommandBuffers = uintptr(unsafe.Pointer(&cbs[0]))
	pVkResetFences.Call(b.device, 1, uintptr(unsafe.Pointer(&b.fence)))
	r, _, _ = pVkQueueSubmit.Call(b.queue, 1, uintptr(unsafe.Pointer(&si)), b.fence)
	if code := int32(r); code != vkSuccess {
		return resultError("vkQueueSubmit", code)
	}
	return b.waitForFence(ctx)
}

func (b *nativeBackendWindows) FreeBuffer(ctx context.Context, buf *nativeBuffer) {
	if buf == nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.device == 0 {
		return
	}
	// Pastikan device idle sebelum membebaskan memori yang mungkin masih
	// dirujuk pekerjaan yang belum selesai.
	pVkQueueWaitIdle.Call(b.queue)
	b.untrackLocked(buf)
	b.freeBufferLocked(buf)
}

// freeBufferLocked melepas seluruh resource Vulkan satu buffer. Pemanggil
// wajib sudah memegang b.mu dan device masih hidup (FreeBuffer dan Destroy
// pemanggilnya; bug-hunt 2026-12-20, BUG-6).
func (b *nativeBackendWindows) freeBufferLocked(buf *nativeBuffer) {
	if buf == nil {
		return
	}
	if buf.stagingData != nil && buf.stagingMem != 0 {
		pVkUnmapMemory.Call(b.device, buf.stagingMem)
	}
	if buf.stagingMem != 0 {
		pVkFreeMemory.Call(b.device, buf.stagingMem, 0)
	}
	if buf.stagingBuf != 0 {
		pVkDestroyBuffer.Call(b.device, buf.stagingBuf, 0)
	}
	if buf.Data != nil && buf.Memory != 0 {
		pVkUnmapMemory.Call(b.device, buf.Memory)
	}
	if buf.Memory != 0 {
		pVkFreeMemory.Call(b.device, buf.Memory, 0)
	}
	if buf.Buffer != 0 {
		pVkDestroyBuffer.Call(b.device, buf.Buffer, 0)
	}
	buf.Buffer, buf.Memory = 0, 0
	buf.stagingBuf, buf.stagingMem = 0, 0
	buf.Data, buf.stagingData = nil, nil
}

// trackLocked mendaftarkan buffer hidup untuk teardown Destroy (BUG-6).
func (b *nativeBackendWindows) trackLocked(buf *nativeBuffer) {
	if b.tracked == nil {
		b.tracked = make(map[*nativeBuffer]struct{})
	}
	b.tracked[buf] = struct{}{}
}

func (b *nativeBackendWindows) untrackLocked(buf *nativeBuffer) {
	delete(b.tracked, buf)
}

// freeAllTrackedLocked melepas seluruh buffer yang masih hidup; dipanggil
// Destroy saat device masih hidup.
func (b *nativeBackendWindows) freeAllTrackedLocked() {
	for buf := range b.tracked {
		b.freeBufferLocked(buf)
	}
	b.tracked = nil
}

func (b *nativeBackendWindows) Synchronize(ctx context.Context) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.queue == 0 {
		return nil
	}
	r, _, _ := pVkQueueWaitIdle.Call(b.queue)
	return resultError("vkQueueWaitIdle", int32(r))
}

// waitForFence polls fence status sambil menghormati pembatalan context.
func (b *nativeBackendWindows) waitForFence(ctx context.Context) error {
	for {
		r, _, _ := pVkGetFenceStatus.Call(b.device, b.fence)
		switch int32(r) {
		case vkSuccess:
			return nil
		case vkNotReady:
			if err := ctx.Err(); err != nil {
				return err
			}
			time.Sleep(200 * time.Microsecond)
		default:
			return resultError("vkGetFenceStatus", int32(r))
		}
	}
}
