//go:build gotorch_gpu

package gpu_test

import (
	"os"
	"testing"
)

// TestGPUHardwareGated adalah placeholder harness untuk runner dengan GPU fisik.
// Tes ini sengaja skip kecuali GOTORCH_GPU_HARDWARE=1 dan runtime nyata
// didaftarkan. Tidak ada klaim eksekusi fisik saat skip.
func TestGPUHardwareGated(t *testing.T) {
	if os.Getenv("GOTORCH_GPU_HARDWARE") != "1" {
		t.Skip("set GOTORCH_GPU_HARDWARE=1 pada runner dengan GPU fisik dan runtime nyata")
	}
	t.Skip("runtime GPU fisik belum terdaftar; harness ini siap untuk integrasi runtime nyata")
}
