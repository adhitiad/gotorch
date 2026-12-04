//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"encoding/binary"
	"math"
	"strconv"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/shape"
	"runtime"
)

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes. Nilainya adalah
// heap global proses (bukan per-operasi), mengandung noise dan overhead
// sampling, sehingga hanya dapat dibandingkan dalam konteks run/lingkungan yang
// sama dan bukan pengganti profiling heap per-operasi.
func benchPeakHeapBytes(b *testing.B) (sample func(), report func()) {
	b.Helper()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	sample = func() {
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	report = func() { b.ReportMetric(float64(peak), "peak-heap-bytes") }
	return sample, report
}

func benchmarkDeviceBuffer(b *testing.B, transferer *gpu.Transferer, values []float64) *gpu.DeviceTensor {
	b.Helper()
	raw := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(value)))
	}
	buffer, _, err := transferer.WriteDeviceBuffer(context.Background(), dtype.Float32, raw)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = buffer.Close() })
	return buffer
}

// BenchmarkGPUKernelElementwiseAdd measures the reference elementwise kernel on
// adapter-owned byte buffers. It does not measure physical device throughput.
func BenchmarkGPUKernelElementwiseAdd(b *testing.B) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		b.Fatal(err)
	}
	kernels := gpu.NewKernelSet()
	ctx := context.Background()

	for _, size := range []int64{1024, 16384} {
		b.Run("float32/n="+strconv.FormatInt(size, 10), func(b *testing.B) {
			left := benchmarkDeviceBuffer(b, transferer, paritySeries(int(size), 1))
			right := benchmarkDeviceBuffer(b, transferer, paritySeries(int(size), 2))
			output, _, err := transferer.AllocateDeviceBuffer(ctx, dtype.Float32, size)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = output.Close() })
			sh, err := shape.New(size)
			if err != nil {
				b.Fatal(err)
			}

			b.ReportAllocs()
			b.SetBytes(size * 4)
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := kernels.Elementwise(ctx, compute.OpAdd, dtype.Float32, left, sh, right, sh, output, sh); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkGPUKernelReduceSum measures the reference reduction kernel.
func BenchmarkGPUKernelReduceSum(b *testing.B) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		b.Fatal(err)
	}
	kernels := gpu.NewKernelSet()
	ctx := context.Background()

	for _, size := range []int64{1024, 16384} {
		b.Run("float32/n="+strconv.FormatInt(size, 10), func(b *testing.B) {
			input := benchmarkDeviceBuffer(b, transferer, paritySeries(int(size), 3))
			output, _, err := transferer.AllocateDeviceBuffer(ctx, dtype.Float32, 1)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = output.Close() })
			inputShape, err := shape.New(size)
			if err != nil {
				b.Fatal(err)
			}
			scalar, err := shape.New()
			if err != nil {
				b.Fatal(err)
			}

			b.ReportAllocs()
			b.SetBytes(size * 4)
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := kernels.Reduce(ctx, compute.OpSum, dtype.Float32, input, inputShape, output, scalar); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkGPUKernelMatMul measures the reference matmul kernel.
func BenchmarkGPUKernelMatMul(b *testing.B) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		b.Fatal(err)
	}
	kernels := gpu.NewKernelSet()
	ctx := context.Background()

	for _, size := range []int64{8, 16, 32} {
		b.Run("float32/n="+strconv.FormatInt(size, 10), func(b *testing.B) {
			numel := size * size
			left := benchmarkDeviceBuffer(b, transferer, paritySeries(int(numel), 5))
			right := benchmarkDeviceBuffer(b, transferer, paritySeries(int(numel), 6))
			output, _, err := transferer.AllocateDeviceBuffer(ctx, dtype.Float32, numel)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = output.Close() })
			sh, err := shape.New(size, size)
			if err != nil {
				b.Fatal(err)
			}

			b.ReportAllocs()
			b.SetBytes(numel * 2 * 4)
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := kernels.MatMul(ctx, dtype.Float32, left, sh, right, sh, output, sh); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}
