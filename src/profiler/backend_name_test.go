package profiler

import "testing"

// TestBackendNameGPU adalah regresi review: kind GPU (4 pada build
// gotorch_gpu) sebelumnya terlabeli "invalid" pada laporan profiler.
func TestBackendNameGPU(t *testing.T) {
	if got := backendName(4); got != "gpu" {
		t.Fatalf("backendName(4) = %q, want gpu", got)
	}
	if got := backendName(99); got != "invalid" {
		t.Fatalf("backendName(99) = %q, want invalid", got)
	}
}
