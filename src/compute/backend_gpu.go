//go:build gotorch_gpu

package compute

// BackendGPU is the GPU backend kind. It is only available when the
// gotorch_gpu build tag is set.
const BackendGPU BackendKind = BackendBLAS + 1
