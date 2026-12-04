//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkGPUTransferRoundTrip measures the bounded host-to-device and
// device-to-host reference transfer loop. The transfer itself is a byte copy, so
// the benchmark does not require physical device memory or a vendor runtime.
func BenchmarkGPUTransferRoundTrip(b *testing.B) {
	config := testConfig()
	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		b.Fatal(err)
	}
	source, err := tensor.From([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	if err != nil {
		b.Fatal(err)
	}
	defer source.Close()

	b.SetBytes(8 * 4 * 2) // float32 2x4 round-trip
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for iteration := 0; iteration < b.N; iteration++ {
		buffer, _, err := transferer.ToDevice(context.Background(), source)
		if err != nil {
			b.Fatal(err)
		}
		if buffer == nil {
			b.Fatal("host-to-device returned no buffer")
		}
		if _, _, err := transferer.ToHost(context.Background(), buffer); err != nil {
			b.Fatal(err)
		}
		if err := buffer.Close(); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}
