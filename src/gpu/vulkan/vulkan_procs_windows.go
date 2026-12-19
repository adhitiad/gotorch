//go:build windows && gotorch_vulkan

package vulkan

import (
	"fmt"
	"sync"
	"syscall"

	"github.com/adhitiad/gotorch/src/errs"
)

// vulkanDLL adalah loader dinamis vulkan-1.dll. Zero-CGO: tidak ada tautan
// saat build; simbol dicari saat runtime melalui syscall.LazyProc.
var vulkanDLL = syscall.NewLazyDLL("vulkan-1.dll")

func proc(name string) *syscall.LazyProc { return vulkanDLL.NewProc(name) }

// Tabel fungsi Vulkan yang dipakai runtime compute. Diisi saat loadProcs.
var (
	pVkCreateInstance                         *syscall.LazyProc
	pVkDestroyInstance                        *syscall.LazyProc
	pVkEnumeratePhysicalDevices               *syscall.LazyProc
	pVkGetPhysicalDeviceProperties            *syscall.LazyProc
	pVkGetPhysicalDeviceQueueFamilyProperties *syscall.LazyProc
	pVkGetPhysicalDeviceMemoryProperties      *syscall.LazyProc
	pVkCreateDevice                           *syscall.LazyProc
	pVkDestroyDevice                          *syscall.LazyProc
	pVkGetDeviceQueue                         *syscall.LazyProc
	pVkAllocateMemory                         *syscall.LazyProc
	pVkFreeMemory                             *syscall.LazyProc
	pVkMapMemory                              *syscall.LazyProc
	pVkUnmapMemory                            *syscall.LazyProc
	pVkCreateBuffer                           *syscall.LazyProc
	pVkDestroyBuffer                          *syscall.LazyProc
	pVkGetBufferMemoryRequirements            *syscall.LazyProc
	pVkBindBufferMemory                       *syscall.LazyProc
	pVkCreateShaderModule                     *syscall.LazyProc
	pVkDestroyShaderModule                    *syscall.LazyProc
	pVkCreateDescriptorSetLayout              *syscall.LazyProc
	pVkDestroyDescriptorSetLayout             *syscall.LazyProc
	pVkCreateDescriptorPool                   *syscall.LazyProc
	pVkDestroyDescriptorPool                  *syscall.LazyProc
	pVkAllocateDescriptorSets                 *syscall.LazyProc
	pVkFreeDescriptorSets                     *syscall.LazyProc
	pVkUpdateDescriptorSets                   *syscall.LazyProc
	pVkCreatePipelineLayout                   *syscall.LazyProc
	pVkDestroyPipelineLayout                  *syscall.LazyProc
	pVkCreateComputePipelines                 *syscall.LazyProc
	pVkDestroyPipeline                        *syscall.LazyProc
	pVkCreateCommandPool                      *syscall.LazyProc
	pVkDestroyCommandPool                     *syscall.LazyProc
	pVkAllocateCommandBuffers                 *syscall.LazyProc
	pVkFreeCommandBuffers                     *syscall.LazyProc
	pVkBeginCommandBuffer                     *syscall.LazyProc
	pVkEndCommandBuffer                       *syscall.LazyProc
	pVkCmdBindPipeline                        *syscall.LazyProc
	pVkCmdBindDescriptorSets                  *syscall.LazyProc
	pVkCmdDispatch                            *syscall.LazyProc
	pVkCmdCopyBuffer                          *syscall.LazyProc
	pVkCreateFence                            *syscall.LazyProc
	pVkDestroyFence                           *syscall.LazyProc
	pVkResetFences                            *syscall.LazyProc
	pVkGetFenceStatus                         *syscall.LazyProc
	pVkQueueSubmit                            *syscall.LazyProc
	pVkQueueWaitIdle                          *syscall.LazyProc
)

var procNames = [...]string{
	"vkCreateInstance", "vkDestroyInstance", "vkEnumeratePhysicalDevices",
	"vkGetPhysicalDeviceProperties", "vkGetPhysicalDeviceQueueFamilyProperties",
	"vkGetPhysicalDeviceMemoryProperties", "vkCreateDevice", "vkDestroyDevice",
	"vkGetDeviceQueue", "vkAllocateMemory", "vkFreeMemory", "vkMapMemory",
	"vkUnmapMemory", "vkCreateBuffer", "vkDestroyBuffer",
	"vkGetBufferMemoryRequirements", "vkBindBufferMemory", "vkCreateShaderModule",
	"vkDestroyShaderModule", "vkCreateDescriptorSetLayout", "vkDestroyDescriptorSetLayout",
	"vkCreateDescriptorPool", "vkDestroyDescriptorPool", "vkAllocateDescriptorSets",
	"vkFreeDescriptorSets", "vkUpdateDescriptorSets", "vkCreatePipelineLayout",
	"vkDestroyPipelineLayout", "vkCreateComputePipelines", "vkDestroyPipeline",
	"vkCreateCommandPool", "vkDestroyCommandPool", "vkAllocateCommandBuffers",
	"vkFreeCommandBuffers", "vkBeginCommandBuffer", "vkEndCommandBuffer",
	"vkCmdBindPipeline", "vkCmdBindDescriptorSets", "vkCmdDispatch", "vkCmdCopyBuffer",
	"vkCreateFence", "vkDestroyFence", "vkResetFences", "vkGetFenceStatus",
	"vkQueueSubmit", "vkQueueWaitIdle",
}

var (
	loadProcsOnce sync.Once
	loadProcsErr  error
)

// loadProcs mengisi tabel fungsi. Aman dipanggil bersamaan dari beberapa
// goroutine (Init backend berbeda, atau Available() yang mem-probe): tabel
// diisi paling banyak satu kali via sync.Once dan error dicache — bug-hunt
// 2026-12-20, BUG-5 (data race write-write pada global sebelum perbaikan).
func loadProcs() error {
	loadProcsOnce.Do(func() {
		loadProcsErr = loadProcsUncached()
	})
	return loadProcsErr
}

func loadProcsUncached() error {
	procs := []**syscall.LazyProc{
		&pVkCreateInstance, &pVkDestroyInstance, &pVkEnumeratePhysicalDevices,
		&pVkGetPhysicalDeviceProperties, &pVkGetPhysicalDeviceQueueFamilyProperties,
		&pVkGetPhysicalDeviceMemoryProperties, &pVkCreateDevice, &pVkDestroyDevice,
		&pVkGetDeviceQueue, &pVkAllocateMemory, &pVkFreeMemory, &pVkMapMemory,
		&pVkUnmapMemory, &pVkCreateBuffer, &pVkDestroyBuffer,
		&pVkGetBufferMemoryRequirements, &pVkBindBufferMemory, &pVkCreateShaderModule,
		&pVkDestroyShaderModule, &pVkCreateDescriptorSetLayout, &pVkDestroyDescriptorSetLayout,
		&pVkCreateDescriptorPool, &pVkDestroyDescriptorPool, &pVkAllocateDescriptorSets,
		&pVkFreeDescriptorSets, &pVkUpdateDescriptorSets, &pVkCreatePipelineLayout,
		&pVkDestroyPipelineLayout, &pVkCreateComputePipelines, &pVkDestroyPipeline,
		&pVkCreateCommandPool, &pVkDestroyCommandPool, &pVkAllocateCommandBuffers,
		&pVkFreeCommandBuffers, &pVkBeginCommandBuffer, &pVkEndCommandBuffer,
		&pVkCmdBindPipeline, &pVkCmdBindDescriptorSets, &pVkCmdDispatch, &pVkCmdCopyBuffer,
		&pVkCreateFence, &pVkDestroyFence, &pVkResetFences, &pVkGetFenceStatus,
		&pVkQueueSubmit, &pVkQueueWaitIdle,
	}
	for i, pp := range procs {
		*pp = proc(procNames[i])
		if err := (*pp).Find(); err != nil {
			return fmt.Errorf("%w: vulkan symbol %s: %w", errs.ErrUnsupportedBackend, procNames[i], err)
		}
	}
	return nil
}
