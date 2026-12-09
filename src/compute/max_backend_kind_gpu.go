//go:build gotorch_gpu

package compute

// BackendRemoteProcess adalah kind backend remote proses (lihat
// max_backend_kind.go untuk semantik dan alasan nilai numeriknya) pada
// build dengan GPU. BackendGPU adalah BackendBLAS+1, jadi nilai ini
// sama dengan BackendBLAS+2 pada build tanpa GPU.
const BackendRemoteProcess BackendKind = BackendGPU + 1

// maxBackendKind returns the maximum valid backend kind including GPU.
func maxBackendKind() BackendKind { return BackendRemoteProcess }
