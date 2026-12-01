//go:build !gotorch_gpu

package compute

// maxBackendKind returns the maximum valid backend kind without GPU.
func maxBackendKind() BackendKind { return BackendBLAS }
