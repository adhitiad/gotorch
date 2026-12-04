package distributed

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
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

func newBenchTransportPair(b *testing.B) (*TCPTransport, *TCPTransport) {
	b.Helper()
	first, err := NewTCPTransport(TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		b.Fatalf("NewTCPTransport w0: %v", err)
	}
	second, err := NewTCPTransport(TCPTransportConfig{Self: "w1", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		first.Close()
		b.Fatalf("NewTCPTransport w1: %v", err)
	}
	if err := first.RegisterPeer("w1", second.Addr()); err != nil {
		first.Close()
		second.Close()
		b.Fatalf("RegisterPeer w1: %v", err)
	}
	if err := second.RegisterPeer("w0", first.Addr()); err != nil {
		first.Close()
		second.Close()
		b.Fatalf("RegisterPeer w0: %v", err)
	}
	b.Cleanup(func() {
		_ = first.Close()
		_ = second.Close()
	})
	return first, second
}

func benchmarkMessage(payload []byte) *Message {
	return &Message{
		Version:   1,
		Type:      MsgTypeHeartbeat,
		RunID:     "benchmark-run",
		WorkerID:  "w0",
		Rank:      0,
		Epoch:     1,
		Sequence:  1,
		Timestamp: time.Now(),
		Payload:   payload,
	}
}

// BenchmarkTCPTransportRoundTrip mengukur communication overhead TCP loopback
// untuk beberapa ukuran payload. Hasilnya adalah latency satu round-trip.
func BenchmarkTCPTransportRoundTrip(b *testing.B) {
	first, second := newBenchTransportPair(b)
	ctx := context.Background()
	for _, size := range []int{64, 4096, 262144} {
		size := size
		b.Run(fmt.Sprintf("bytes=%d", size), func(b *testing.B) {
			message := benchmarkMessage(make([]byte, size))
			b.SetBytes(int64(size))
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := first.Send(ctx, "w1", message); err != nil {
					b.Fatalf("Send: %v", err)
				}
				if _, err := second.Recv(ctx); err != nil {
					b.Fatalf("Recv: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkTCPTransportAllReduceTwoWorkers mengukur waktu sinkronisasi satu
// all-reduce dua worker melalui TCP loopback.
func BenchmarkTCPTransportAllReduceTwoWorkers(b *testing.B) {
	first, second := newBenchTransportPair(b)
	ctx := context.Background()
	const elements = 1024
	values := make([]float64, elements)
	for i := range values {
		values[i] = float64(i + 1)
	}
	payload := float64sToBytes(values)
	toSecond := benchmarkMessage(payload)
	toFirst := benchmarkMessage(payload)
	toFirst.WorkerID = "w1"
	toFirst.Rank = 1

	b.SetBytes(int64(len(payload) * 2))
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := first.Send(ctx, "w1", toSecond); err != nil {
			b.Fatalf("Send w0->w1: %v", err)
		}
		if _, err := second.Recv(ctx); err != nil {
			b.Fatalf("Recv w1: %v", err)
		}
		if err := second.Send(ctx, "w0", toFirst); err != nil {
			b.Fatalf("Send w1->w0: %v", err)
		}
		if _, err := first.Recv(ctx); err != nil {
			b.Fatalf("Recv w0: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

func benchmarkCheckpoint(params int) *DistributedCheckpoint {
	model := make([]float32, params)
	optimizer := make([]float32, params/4)
	for i := range model {
		model[i] = float32(i) * 0.5
	}
	for i := range optimizer {
		optimizer[i] = float32(i) * 0.25
	}
	return &DistributedCheckpoint{
		Version:         DefaultDistributedCheckpointVersion,
		RunID:           "benchmark-run",
		Epoch:           1,
		WorldSize:       2,
		Rank:            0,
		Batch:           10,
		Timestamp:       time.Now(),
		DType:           dtype.Float32,
		ModelParams:     model,
		OptimizerParams: optimizer,
		Metadata:        map[string]string{"format": "benchmark"},
	}
}

// BenchmarkDistributedCheckpointSave mengukur waktu dan alokasi checkpoint
// save, termasuk penulisan atomic tmp+rename.
func BenchmarkDistributedCheckpointSave(b *testing.B) {
	for _, params := range []int{1000, 100000} {
		params := params
		b.Run(fmt.Sprintf("params=%d", params), func(b *testing.B) {
			dir := b.TempDir()
			checkpoint := benchmarkCheckpoint(params)
			path := filepath.Join(dir, "checkpoint.bin")
			b.SetBytes(int64((len(checkpoint.ModelParams) + len(checkpoint.OptimizerParams)) * 4))
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := checkpoint.Save(path); err != nil {
					b.Fatalf("Save: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkDistributedCheckpointLoad mengukur waktu dan alokasi load checkpoint.
func BenchmarkDistributedCheckpointLoad(b *testing.B) {
	for _, params := range []int{1000, 100000} {
		params := params
		b.Run(fmt.Sprintf("params=%d", params), func(b *testing.B) {
			dir := b.TempDir()
			checkpoint := benchmarkCheckpoint(params)
			path := filepath.Join(dir, "checkpoint.bin")
			if err := checkpoint.Save(path); err != nil {
				b.Fatalf("Save fixture: %v", err)
			}
			b.SetBytes(int64((len(checkpoint.ModelParams) + len(checkpoint.OptimizerParams)) * 4))
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := Load(path); err != nil {
					b.Fatalf("Load: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkRecoverFromDeadWorker mengukur waktu dan alokasi pemulihan
// checkpoint worker yang mati, termasuk scan direktori dan load file.
func BenchmarkRecoverFromDeadWorker(b *testing.B) {
	dir := b.TempDir()
	checkpoint := benchmarkCheckpoint(10000)
	checkpoint.Rank = 1
	path := filepath.Join(dir, "checkpoint_rank1_batch10.bin")
	if err := checkpoint.Save(path); err != nil {
		b.Fatalf("Save fixture: %v", err)
	}
	manager := NewCheckpointManager(dir, 0, 2)
	b.SetBytes(int64((len(checkpoint.ModelParams) + len(checkpoint.OptimizerParams)) * 4))
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := manager.RecoverFromDeadWorker("w1"); err != nil {
			b.Fatalf("RecoverFromDeadWorker: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}
