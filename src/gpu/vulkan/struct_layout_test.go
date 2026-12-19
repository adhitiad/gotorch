//go:build amd64 || arm64

package vulkan

import (
	"testing"
	"unsafe"
)

// TestBufferCopyLayout memverifikasi VkBufferCopy (3x VkDeviceSize = 24 byte).
func TestBufferCopyLayout(t *testing.T) {
	var v vkBufferCopy
	if unsafe.Sizeof(v) != 24 {
		t.Errorf("size = %d, want 24", unsafe.Sizeof(v))
	}
	if unsafe.Offsetof(v.SrcOffset) != 0 || unsafe.Offsetof(v.DstOffset) != 8 || unsafe.Offsetof(v.Size) != 16 {
		t.Errorf("offsets = %d/%d/%d, want 0/8/16",
			unsafe.Offsetof(v.SrcOffset), unsafe.Offsetof(v.DstOffset), unsafe.Offsetof(v.Size))
	}
}

// TestStructLayouts memverifikasi offset dan ukuran setiap struct ABI yang
// dikirim ke driver Vulkan terhadap nilai C yang diharapkan (amd64/arm64,
// pointer 8 byte). Layout yang salah adalah bug crash driver yang sunyi, jadi
// pemeriksaan ini dijalankan tanpa hardware.
func TestStructLayouts(t *testing.T) {
	type field struct {
		name   string
		offset uintptr
		size   uintptr
	}
	cases := []struct {
		name   string
		size   uintptr
		fields []field
		get    func(any) []field
	}{
		{
			name: "VkCommandBufferAllocateInfo", size: 32,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"CommandPool", 16, 8}, {"Level", 24, 4}, {"CommandBufferCount", 28, 4}},
			get: func(v any) []field {
				s := v.(*vkCommandBufferAllocateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"CommandPool", unsafe.Offsetof(s.CommandPool), unsafe.Sizeof(s.CommandPool)},
					{"Level", unsafe.Offsetof(s.Level), unsafe.Sizeof(s.Level)},
					{"CommandBufferCount", unsafe.Offsetof(s.CommandBufferCount), unsafe.Sizeof(s.CommandBufferCount)},
				}
			},
		},
		{
			name: "VkCommandPoolCreateInfo", size: 24,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"QueueFamilyIndex", 20, 4}},
			get: func(v any) []field {
				s := v.(*vkCommandPoolCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"QueueFamilyIndex", unsafe.Offsetof(s.QueueFamilyIndex), unsafe.Sizeof(s.QueueFamilyIndex)},
				}
			},
		},
		{
			name: "VkDescriptorSetAllocateInfo", size: 40,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"DescriptorPool", 16, 8}, {"DescriptorSetCount", 24, 4}, {"PSetLayouts", 32, 8}},
			get: func(v any) []field {
				s := v.(*vkDescriptorSetAllocateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"DescriptorPool", unsafe.Offsetof(s.DescriptorPool), unsafe.Sizeof(s.DescriptorPool)},
					{"DescriptorSetCount", unsafe.Offsetof(s.DescriptorSetCount), unsafe.Sizeof(s.DescriptorSetCount)},
					{"PSetLayouts", unsafe.Offsetof(s.PSetLayouts), unsafe.Sizeof(s.PSetLayouts)},
				}
			},
		},
		{
			name: "VkWriteDescriptorSet", size: 64,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"DstSet", 16, 8}, {"DstBinding", 24, 4}, {"DstArrayElement", 28, 4}, {"DescriptorCount", 32, 4}, {"DescriptorType", 36, 4}, {"PImageInfo", 40, 8}, {"PBufferInfo", 48, 8}, {"PTexelBufferView", 56, 8}},
			get: func(v any) []field {
				s := v.(*vkWriteDescriptorSet)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"DstSet", unsafe.Offsetof(s.DstSet), unsafe.Sizeof(s.DstSet)},
					{"DstBinding", unsafe.Offsetof(s.DstBinding), unsafe.Sizeof(s.DstBinding)},
					{"DstArrayElement", unsafe.Offsetof(s.DstArrayElement), unsafe.Sizeof(s.DstArrayElement)},
					{"DescriptorCount", unsafe.Offsetof(s.DescriptorCount), unsafe.Sizeof(s.DescriptorCount)},
					{"DescriptorType", unsafe.Offsetof(s.DescriptorType), unsafe.Sizeof(s.DescriptorType)},
					{"PImageInfo", unsafe.Offsetof(s.PImageInfo), unsafe.Sizeof(s.PImageInfo)},
					{"PBufferInfo", unsafe.Offsetof(s.PBufferInfo), unsafe.Sizeof(s.PBufferInfo)},
					{"PTexelBufferView", unsafe.Offsetof(s.PTexelBufferView), unsafe.Sizeof(s.PTexelBufferView)},
				}
			},
		},
		{
			name: "VkDescriptorBufferInfo", size: 24,
			fields: []field{{"Buffer", 0, 8}, {"Offset", 8, 8}, {"Range", 16, 8}},
			get: func(v any) []field {
				s := v.(*vkDescriptorBufferInfo)
				return []field{
					{"Buffer", unsafe.Offsetof(s.Buffer), unsafe.Sizeof(s.Buffer)},
					{"Offset", unsafe.Offsetof(s.Offset), unsafe.Sizeof(s.Offset)},
					{"Range", unsafe.Offsetof(s.Range), unsafe.Sizeof(s.Range)},
				}
			},
		},
		{
			name: "VkSubmitInfo", size: 72,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"WaitSemaphoreCount", 16, 4}, {"PWaitSemaphores", 24, 8}, {"PWaitDstStageMask", 32, 8}, {"CommandBufferCount", 40, 4}, {"PCommandBuffers", 48, 8}, {"SignalSemaphoreCount", 56, 4}, {"PSignalSemaphores", 64, 8}},
			get: func(v any) []field {
				s := v.(*vkSubmitInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"WaitSemaphoreCount", unsafe.Offsetof(s.WaitSemaphoreCount), unsafe.Sizeof(s.WaitSemaphoreCount)},
					{"PWaitSemaphores", unsafe.Offsetof(s.PWaitSemaphores), unsafe.Sizeof(s.PWaitSemaphores)},
					{"PWaitDstStageMask", unsafe.Offsetof(s.PWaitDstStageMask), unsafe.Sizeof(s.PWaitDstStageMask)},
					{"CommandBufferCount", unsafe.Offsetof(s.CommandBufferCount), unsafe.Sizeof(s.CommandBufferCount)},
					{"PCommandBuffers", unsafe.Offsetof(s.PCommandBuffers), unsafe.Sizeof(s.PCommandBuffers)},
					{"SignalSemaphoreCount", unsafe.Offsetof(s.SignalSemaphoreCount), unsafe.Sizeof(s.SignalSemaphoreCount)},
					{"PSignalSemaphores", unsafe.Offsetof(s.PSignalSemaphores), unsafe.Sizeof(s.PSignalSemaphores)},
				}
			},
		},
		{
			name: "VkCommandBufferBeginInfo", size: 32,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"PInheritanceInfo", 24, 8}},
			get: func(v any) []field {
				s := v.(*vkCommandBufferBeginInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"PInheritanceInfo", unsafe.Offsetof(s.PInheritanceInfo), unsafe.Sizeof(s.PInheritanceInfo)},
				}
			},
		},
		{
			name: "VkShaderModuleCreateInfo", size: 40,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"CodeSize", 24, 8}, {"PCode", 32, 8}},
			get: func(v any) []field {
				s := v.(*vkShaderModuleCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"CodeSize", unsafe.Offsetof(s.CodeSize), unsafe.Sizeof(s.CodeSize)},
					{"PCode", unsafe.Offsetof(s.PCode), unsafe.Sizeof(s.PCode)},
				}
			},
		},
		{
			name: "VkPipelineShaderStageCreateInfo", size: 48,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"Stage", 20, 4}, {"Module", 24, 8}, {"PName", 32, 8}, {"PSpecializationInfo", 40, 8}},
			get: func(v any) []field {
				s := v.(*vkPipelineShaderStageCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"Stage", unsafe.Offsetof(s.Stage), unsafe.Sizeof(s.Stage)},
					{"Module", unsafe.Offsetof(s.Module), unsafe.Sizeof(s.Module)},
					{"PName", unsafe.Offsetof(s.PName), unsafe.Sizeof(s.PName)},
					{"PSpecializationInfo", unsafe.Offsetof(s.PSpecializationInfo), unsafe.Sizeof(s.PSpecializationInfo)},
				}
			},
		},
		{
			name: "VkComputePipelineCreateInfo", size: 96,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"Stage", 24, 48}, {"Layout", 72, 8}, {"BasePipelineHandle", 80, 8}, {"BasePipelineIndex", 88, 4}},
			get: func(v any) []field {
				s := v.(*vkComputePipelineCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"Stage", unsafe.Offsetof(s.Stage), unsafe.Sizeof(s.Stage)},
					{"Layout", unsafe.Offsetof(s.Layout), unsafe.Sizeof(s.Layout)},
					{"BasePipelineHandle", unsafe.Offsetof(s.BasePipelineHandle), unsafe.Sizeof(s.BasePipelineHandle)},
					{"BasePipelineIndex", unsafe.Offsetof(s.BasePipelineIndex), unsafe.Sizeof(s.BasePipelineIndex)},
				}
			},
		},
		{
			name: "VkDescriptorSetLayoutCreateInfo", size: 32,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"BindingCount", 20, 4}, {"PBindings", 24, 8}},
			get: func(v any) []field {
				s := v.(*vkDescriptorSetLayoutCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"BindingCount", unsafe.Offsetof(s.BindingCount), unsafe.Sizeof(s.BindingCount)},
					{"PBindings", unsafe.Offsetof(s.PBindings), unsafe.Sizeof(s.PBindings)},
				}
			},
		},
		{
			name: "VkDescriptorSetLayoutBinding", size: 24,
			fields: []field{{"Binding", 0, 4}, {"DescriptorType", 4, 4}, {"DescriptorCount", 8, 4}, {"StageFlags", 12, 4}, {"PImmutableSamplers", 16, 8}},
			get: func(v any) []field {
				s := v.(*vkDescriptorSetLayoutBinding)
				return []field{
					{"Binding", unsafe.Offsetof(s.Binding), unsafe.Sizeof(s.Binding)},
					{"DescriptorType", unsafe.Offsetof(s.DescriptorType), unsafe.Sizeof(s.DescriptorType)},
					{"DescriptorCount", unsafe.Offsetof(s.DescriptorCount), unsafe.Sizeof(s.DescriptorCount)},
					{"StageFlags", unsafe.Offsetof(s.StageFlags), unsafe.Sizeof(s.StageFlags)},
					{"PImmutableSamplers", unsafe.Offsetof(s.PImmutableSamplers), unsafe.Sizeof(s.PImmutableSamplers)},
				}
			},
		},
		{
			name: "VkPipelineLayoutCreateInfo", size: 48,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"SetLayoutCount", 20, 4}, {"PSetLayouts", 24, 8}, {"PushConstantRangeCount", 32, 4}, {"PPushConstantRanges", 40, 8}},
			get: func(v any) []field {
				s := v.(*vkPipelineLayoutCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"SetLayoutCount", unsafe.Offsetof(s.SetLayoutCount), unsafe.Sizeof(s.SetLayoutCount)},
					{"PSetLayouts", unsafe.Offsetof(s.PSetLayouts), unsafe.Sizeof(s.PSetLayouts)},
					{"PushConstantRangeCount", unsafe.Offsetof(s.PushConstantRangeCount), unsafe.Sizeof(s.PushConstantRangeCount)},
					{"PPushConstantRanges", unsafe.Offsetof(s.PPushConstantRanges), unsafe.Sizeof(s.PPushConstantRanges)},
				}
			},
		},
		{
			name: "VkBufferCreateInfo", size: 56,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"Flags", 16, 4}, {"Size", 24, 8}, {"Usage", 32, 4}, {"SharingMode", 36, 4}, {"QueueFamilyIndexCount", 40, 4}, {"PQueueFamilyIndices", 48, 8}},
			get: func(v any) []field {
				s := v.(*vkBufferCreateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"Flags", unsafe.Offsetof(s.Flags), unsafe.Sizeof(s.Flags)},
					{"Size", unsafe.Offsetof(s.Size), unsafe.Sizeof(s.Size)},
					{"Usage", unsafe.Offsetof(s.Usage), unsafe.Sizeof(s.Usage)},
					{"SharingMode", unsafe.Offsetof(s.SharingMode), unsafe.Sizeof(s.SharingMode)},
					{"QueueFamilyIndexCount", unsafe.Offsetof(s.QueueFamilyIndexCount), unsafe.Sizeof(s.QueueFamilyIndexCount)},
					{"PQueueFamilyIndices", unsafe.Offsetof(s.PQueueFamilyIndices), unsafe.Sizeof(s.PQueueFamilyIndices)},
				}
			},
		},
		{
			name: "VkMemoryAllocateInfo", size: 32,
			fields: []field{{"SType", 0, 4}, {"PNext", 8, 8}, {"AllocationSize", 16, 8}, {"MemoryTypeIndex", 24, 4}},
			get: func(v any) []field {
				s := v.(*vkMemoryAllocateInfo)
				return []field{
					{"SType", unsafe.Offsetof(s.SType), unsafe.Sizeof(s.SType)},
					{"PNext", unsafe.Offsetof(s.PNext), unsafe.Sizeof(s.PNext)},
					{"AllocationSize", unsafe.Offsetof(s.AllocationSize), unsafe.Sizeof(s.AllocationSize)},
					{"MemoryTypeIndex", unsafe.Offsetof(s.MemoryTypeIndex), unsafe.Sizeof(s.MemoryTypeIndex)},
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var sample any
			switch tc.name {
			case "VkCommandBufferAllocateInfo":
				sample = &vkCommandBufferAllocateInfo{}
			case "VkCommandPoolCreateInfo":
				sample = &vkCommandPoolCreateInfo{}
			case "VkDescriptorSetAllocateInfo":
				sample = &vkDescriptorSetAllocateInfo{}
			case "VkWriteDescriptorSet":
				sample = &vkWriteDescriptorSet{}
			case "VkDescriptorBufferInfo":
				sample = &vkDescriptorBufferInfo{}
			case "VkSubmitInfo":
				sample = &vkSubmitInfo{}
			case "VkCommandBufferBeginInfo":
				sample = &vkCommandBufferBeginInfo{}
			case "VkShaderModuleCreateInfo":
				sample = &vkShaderModuleCreateInfo{}
			case "VkPipelineShaderStageCreateInfo":
				sample = &vkPipelineShaderStageCreateInfo{}
			case "VkComputePipelineCreateInfo":
				sample = &vkComputePipelineCreateInfo{}
			case "VkDescriptorSetLayoutCreateInfo":
				sample = &vkDescriptorSetLayoutCreateInfo{}
			case "VkDescriptorSetLayoutBinding":
				sample = &vkDescriptorSetLayoutBinding{}
			case "VkPipelineLayoutCreateInfo":
				sample = &vkPipelineLayoutCreateInfo{}
			case "VkBufferCreateInfo":
				sample = &vkBufferCreateInfo{}
			case "VkMemoryAllocateInfo":
				sample = &vkMemoryAllocateInfo{}
			}
			got := tc.get(sample)
			if len(got) != len(tc.fields) {
				t.Fatalf("field count mismatch")
			}
			for i, want := range tc.fields {
				g := got[i]
				if g.name != want.name {
					t.Fatalf("field %d name = %s, want %s", i, g.name, want.name)
				}
				if g.offset != want.offset {
					t.Errorf("%s.%s offset = %d, want %d", tc.name, g.name, g.offset, want.offset)
				}
				if g.size != want.size {
					t.Errorf("%s.%s size = %d, want %d", tc.name, g.name, g.size, want.size)
				}
			}
			// Total size check via the first field's sample.
			var sz uintptr
			switch v := sample.(type) {
			case *vkCommandBufferAllocateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkCommandPoolCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkDescriptorSetAllocateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkWriteDescriptorSet:
				sz = unsafe.Sizeof(*v)
			case *vkDescriptorBufferInfo:
				sz = unsafe.Sizeof(*v)
			case *vkSubmitInfo:
				sz = unsafe.Sizeof(*v)
			case *vkCommandBufferBeginInfo:
				sz = unsafe.Sizeof(*v)
			case *vkShaderModuleCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkPipelineShaderStageCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkComputePipelineCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkDescriptorSetLayoutCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkDescriptorSetLayoutBinding:
				sz = unsafe.Sizeof(*v)
			case *vkPipelineLayoutCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkBufferCreateInfo:
				sz = unsafe.Sizeof(*v)
			case *vkMemoryAllocateInfo:
				sz = unsafe.Sizeof(*v)
			}
			if sz != tc.size {
				t.Errorf("%s total size = %d, want %d", tc.name, sz, tc.size)
			}
		})
	}
}
