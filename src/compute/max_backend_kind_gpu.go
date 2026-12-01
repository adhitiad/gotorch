//go:build gotorch_gpu

package compute

// maxBackendKind returns the maximum valid backend kind including GPU.
func maxBackendKind() BackendKind { return BackendGPU }
