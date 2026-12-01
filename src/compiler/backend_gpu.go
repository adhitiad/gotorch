//go:build gotorch_gpu

package compiler

import "github.com/adhitiad/gotorch/src/compute"

// gpuBackendKind returns the GPU backend kind (only available with gotorch_gpu).
func gpuBackendKind() compute.BackendKind { return compute.BackendGPU }
