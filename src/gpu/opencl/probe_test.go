package opencl

import (
	"fmt"
	"testing"
)

func TestProbeGPUDevices(t *testing.T) {
	detected := RuntimeDetected()
	devs, err := ProbeGPUDevices()
	if err != nil {
		t.Fatalf("ProbeGPUDevices: %v", err)
	}
	t.Logf("runtime_detected=%v devices=%d", detected, len(devs))
	for i, d := range devs {
		t.Logf("[%d] name=%q vendor=%q platform=%q/%q max_alloc=%d global=%d", i, d.Name, d.Vendor, d.Platform.Name, d.Platform.Vendor, d.MaxMemAllocSize, d.GlobalMemSize)
	}
	if !detected {
		t.Log("OpenCL runtime tidak terdeteksi; probe mengembalikan kosong")
	}
	_ = fmt.Sprint(devs)
}
