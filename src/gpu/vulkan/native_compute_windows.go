//go:build windows && gotorch_vulkan

package vulkan

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
)

// RunCompute menyusun pipeline (dengan cache berdasarkan SPIR-V + jumlah
// binding), merekam satu command buffer, melakukan dispatch, dan menunggu
// fence sebelum kembali sehingga data output siap dibaca host.
func (b *nativeBackendWindows) RunCompute(ctx context.Context, spirv []byte, local, groups [3]uint32, bindings []*nativeBuffer) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(spirv) == 0 {
		return fmt.Errorf("%w: modul SPIR-V kosong", errs.ErrInvalidArgument)
	}
	if len(bindings) == 0 || len(bindings) > 16 {
		return fmt.Errorf("%w: jumlah binding %d di luar 1..16", errs.ErrInvalidArgument, len(bindings))
	}
	for i, buf := range bindings {
		if buf == nil || buf.Buffer == 0 {
			return fmt.Errorf("%w: binding %d nil", errs.ErrInvalidArgument, i)
		}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.initialized || b.destroyed {
		return fmt.Errorf("%w: backend belum terinisialisasi", errs.ErrInvalidState)
	}
	cp, err := b.pipelineFor(spirv, uint32(len(bindings)))
	if err != nil {
		return err
	}
	return b.dispatch(ctx, cp, groups, bindings)
}

func (b *nativeBackendWindows) pipelineKey(spirv []byte, bindingCount uint32) string {
	h := sha256.New()
	h.Write(spirv)
	var bc [4]byte
	binary.LittleEndian.PutUint32(bc[:], bindingCount)
	h.Write(bc[:])
	return hex.EncodeToString(h.Sum(nil))
}

// pipelineFor mengembalikan (atau membuat) pipeline ter-cache untuk SPIR-V dan
// jumlah binding tertentu.
func (b *nativeBackendWindows) pipelineFor(spirv []byte, bindingCount uint32) (*cachedPipeline, error) {
	key := b.pipelineKey(spirv, bindingCount)
	if cp, ok := b.pipelines[key]; ok {
		return cp, nil
	}
	cp := &cachedPipeline{bindingCount: bindingCount}
	cleanup := func() {
		if cp.pipeline != 0 {
			pVkDestroyPipeline.Call(b.device, cp.pipeline, 0)
			cp.pipeline = 0
		}
		if cp.layout != 0 {
			pVkDestroyPipelineLayout.Call(b.device, cp.layout, 0)
			cp.layout = 0
		}
		if cp.setLayout != 0 {
			pVkDestroyDescriptorSetLayout.Call(b.device, cp.setLayout, 0)
			cp.setLayout = 0
		}
	}
	// Descriptor set layout: bindingCount storage buffer pada set 0.
	layoutBindings := make([]vkDescriptorSetLayoutBinding, bindingCount)
	for i := uint32(0); i < bindingCount; i++ {
		layoutBindings[i].Binding = i
		layoutBindings[i].DescriptorType = vkDescriptorTypeStorageBuffer
		layoutBindings[i].DescriptorCount = 1
		layoutBindings[i].StageFlags = vkShaderStageCompute
	}
	var dslci vkDescriptorSetLayoutCreateInfo
	dslci.SType = vkStructureTypeDescriptorSetLayoutInfo
	dslci.BindingCount = bindingCount
	dslci.PBindings = uintptr(unsafe.Pointer(&layoutBindings[0]))
	var setLayout uintptr
	r, _, _ := pVkCreateDescriptorSetLayout.Call(b.device, uintptr(unsafe.Pointer(&dslci)), 0, uintptr(unsafe.Pointer(&setLayout)))
	if code := int32(r); code != vkSuccess {
		cleanup()
		return nil, resultError("vkCreateDescriptorSetLayout", code)
	}
	cp.setLayout = setLayout
	// Pipeline layout mereferensikan set layout di set 0.
	var layouts [1]uintptr
	layouts[0] = setLayout
	var plci vkPipelineLayoutCreateInfo
	plci.SType = vkStructureTypePipelineLayoutCreateInfo
	plci.SetLayoutCount = 1
	plci.PSetLayouts = uintptr(unsafe.Pointer(&layouts[0]))
	var layout uintptr
	r, _, _ = pVkCreatePipelineLayout.Call(b.device, uintptr(unsafe.Pointer(&plci)), 0, uintptr(unsafe.Pointer(&layout)))
	if code := int32(r); code != vkSuccess {
		cleanup()
		return nil, resultError("vkCreatePipelineLayout", code)
	}
	cp.layout = layout
	// Shader module dari SPIR-V.
	var smci vkShaderModuleCreateInfo
	smci.SType = vkStructureTypeShaderModuleCreateInfo
	smci.CodeSize = uint64(len(spirv))
	smci.PCode = uintptr(unsafe.Pointer(&spirv[0]))
	var module uintptr
	r, _, _ = pVkCreateShaderModule.Call(b.device, uintptr(unsafe.Pointer(&smci)), 0, uintptr(unsafe.Pointer(&module)))
	if code := int32(r); code != vkSuccess {
		cleanup()
		return nil, resultError("vkCreateShaderModule", code)
	}
	// Compute pipeline.
	_, entryPtr := cStringField(b.entryBuf)
	var stage vkPipelineShaderStageCreateInfo
	stage.SType = vkStructureTypePipelineShaderStageInfo
	stage.Stage = vkShaderStageCompute
	stage.Module = module
	stage.PName = entryPtr
	var cpci vkComputePipelineCreateInfo
	cpci.SType = vkStructureTypeComputePipelineCreateInfo
	cpci.Stage = stage
	cpci.Layout = layout
	var pipeline uintptr
	r, _, _ = pVkCreateComputePipelines.Call(b.device, 0, 1, uintptr(unsafe.Pointer(&cpci)), 0, uintptr(unsafe.Pointer(&pipeline)))
	// Shader module dapat dilepas setelah pipeline dibuat.
	pVkDestroyShaderModule.Call(b.device, module, 0)
	if code := int32(r); code != vkSuccess {
		cleanup()
		return nil, resultError("vkCreateComputePipelines", code)
	}
	cp.pipeline = pipeline
	b.pipelines[key] = cp
	return cp, nil
}

func (b *nativeBackendWindows) dispatch(ctx context.Context, cp *cachedPipeline, groups [3]uint32, bindings []*nativeBuffer) error {
	// Alokasi command buffer.
	var cbai vkCommandBufferAllocateInfo
	cbai.SType = vkStructureTypeCommandBufferAllocInfo
	cbai.CommandPool = b.commandPool
	cbai.Level = vkCommandBufferLevelPrimary
	cbai.CommandBufferCount = 1
	var cmdBuffer uintptr
	r, _, _ := pVkAllocateCommandBuffers.Call(b.device, uintptr(unsafe.Pointer(&cbai)), 0, uintptr(unsafe.Pointer(&cmdBuffer)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkAllocateCommandBuffers", code)
	}
	defer pVkFreeCommandBuffers.Call(b.device, b.commandPool, 1, uintptr(unsafe.Pointer(&cmdBuffer)))

	// Alokasi descriptor set dan tulis binding buffer.
	var layouts [1]uintptr
	layouts[0] = cp.setLayout
	var dsai vkDescriptorSetAllocateInfo
	dsai.SType = vkStructureTypeDescriptorSetAllocate
	dsai.DescriptorPool = b.descriptorPool
	dsai.DescriptorSetCount = 1
	dsai.PSetLayouts = uintptr(unsafe.Pointer(&layouts[0]))
	var set uintptr
	r, _, _ = pVkAllocateDescriptorSets.Call(b.device, uintptr(unsafe.Pointer(&dsai)), 0, uintptr(unsafe.Pointer(&set)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkAllocateDescriptorSets", code)
	}
	defer func() {
		pVkFreeDescriptorSets.Call(b.device, b.descriptorPool, 1, uintptr(unsafe.Pointer(&set)))
	}()

	writes := make([]vkWriteDescriptorSet, len(bindings))
	bufInfos := make([]vkDescriptorBufferInfo, len(bindings))
	for i, buf := range bindings {
		bufInfos[i].Buffer = buf.Buffer
		bufInfos[i].Offset = 0
		bufInfos[i].Range = vkWholeSize
		writes[i].SType = vkStructureTypeWriteDescriptorSet
		writes[i].DstSet = set
		writes[i].DstBinding = uint32(i)
		writes[i].DescriptorCount = 1
		writes[i].DescriptorType = vkDescriptorTypeStorageBuffer
		writes[i].PBufferInfo = uintptr(unsafe.Pointer(&bufInfos[i]))
	}
	pVkUpdateDescriptorSets.Call(b.device, uintptr(len(writes)), uintptr(unsafe.Pointer(&writes[0])), 0, 0)

	// Rekam command buffer.
	var bbi vkCommandBufferBeginInfo
	bbi.SType = vkStructureTypeCommandBufferBeginInfo
	bbi.Flags = vkCommandBufferUsageOneTime
	r, _, _ = pVkBeginCommandBuffer.Call(cmdBuffer, uintptr(unsafe.Pointer(&bbi)))
	if code := int32(r); code != vkSuccess {
		return resultError("vkBeginCommandBuffer", code)
	}
	pVkCmdBindPipeline.Call(cmdBuffer, vkPipelineBindPointCompute, cp.pipeline)
	var sets [1]uintptr
	sets[0] = set
	pVkCmdBindDescriptorSets.Call(cmdBuffer, vkPipelineBindPointCompute, cp.layout, 0, 1,
		uintptr(unsafe.Pointer(&sets[0])), 0, 0)
	pVkCmdDispatch.Call(cmdBuffer, uintptr(groups[0]), uintptr(groups[1]), uintptr(groups[2]))
	r, _, _ = pVkEndCommandBuffer.Call(cmdBuffer)
	if code := int32(r); code != vkSuccess {
		return resultError("vkEndCommandBuffer", code)
	}

	// Submit dengan fence lalu tunggu.
	var cbs [1]uintptr
	cbs[0] = cmdBuffer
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
