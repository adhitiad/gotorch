//go:build !gotorch_gpu

package compute

// BackendRemoteProcess adalah kind backend yang mendelegasikan eksekusi
// ke worker proses terpisah lewat protokol adapterproto. Kind ini hanya
// tersedia sebagai backend yang diregistrasikan eksplisit oleh aplikasi;
// registry bawaan tidak pernah memilihnya secara diam-diam.
//
// Nilainya sengaja BackendBLAS+2 pada kedua konfigurasi build (di build
// gotorch_gpu itu sama dengan BackendGPU+1): BackendKind muncul dalam
// field JSON compiler/extension/inference, jadi nilai numeriknya harus
// stabil lintas build-tag. Nilai BackendBLAS+1 dicadangkan untuk GPU
// dan tidak pernah dipakai remote pada build mana pun.
const BackendRemoteProcess BackendKind = BackendBLAS + 2

// maxBackendKind returns the maximum valid backend kind without GPU.
func maxBackendKind() BackendKind { return BackendRemoteProcess }
