//go:build !gotorch_gpu

package compiler

import "github.com/adhitiad/gotorch/src/compute"

// gpuBackendKind returns the GPU backend kind (not available without gotorch_gpu).
func gpuBackendKind() compute.BackendKind { return compute.BackendInvalid }
