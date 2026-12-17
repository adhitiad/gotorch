//go:build !goexperiment.simd || (!amd64 && !arm64)

package compute

// NewSIMDCPUBackend returns nil when the experimental SIMD API is not enabled
// or the target architecture has no GoTorch SIMD kernel.
func NewSIMDCPUBackend() Backend { return nil }

// NewSIMDCPUBackendWithWorkers returns nil when the experimental SIMD API is
// not enabled or the target architecture has no GoTorch SIMD kernel.
func NewSIMDCPUBackendWithWorkers(int) Backend { return nil }

// SIMDAvailable melaporkan apakah backend SIMD tersedia pada runtime ini.
// Pada build tanpa tag goexperiment.simd atau di luar amd64/arm64 selalu
// false karena tidak ada kernel SIMD yang di-kompilasi.
func SIMDAvailable() bool { return false }
