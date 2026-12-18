package inference

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/storage"
)

// BenchmarkGGUFLoadResidency mencatat seri residency per jalur load (T49.11
// R2/butir 2): mmap vs file fallback x eager vs lazy.
//
// Pemisahan metrik:
//   - ESTIMASI accounting: mapped-bytes-est, open-mappings-est, handles-est
//     (delta terhadap baseline selama satu load).
//   - TERUKUR best-effort: resident-bytes-measured (RSS proses; hanya bila
//     platform mendukung).
//   - Latency/alokasi: ns/op, B/op; peak live heap: peak-heap-bytes.
//
// Bytes COPIED tidak diinstrumentasi: B/op adalah proxy alokasi, bukan
// penghitung copy, dan tidak ada klaim zero-copy.
func BenchmarkGGUFLoadResidency(b *testing.B) {
	art, path := writeMinimalGGUFForLazyTest(b)
	limits := interop.DefaultGGUFLimits()
	for _, preferMmap := range []bool{true, false} {
		for _, materialization := range []MaterializationPolicy{MaterializeEager, MaterializeLazy} {
			b.Run(fmt.Sprintf("mmap=%v/%s", preferMmap, materialization), func(b *testing.B) {
				opts := LoadOptions{DType: "F32", Materialization: materialization}
				baseline := storage.Stats()
				probe, err := LoadGGUFModelReadOnly(context.Background(), art, path, limits, opts, preferMmap)
				if err != nil {
					b.Fatalf("probe load: %v", err)
				}
				during := storage.Stats()
				report := storage.SnapshotResidency()
				if err := probe.Close(context.Background()); err != nil {
					b.Fatalf("probe close: %v", err)
				}
				if after := storage.Stats(); after != baseline {
					b.Fatalf("storage leak after close: after=%+v baseline=%+v", after, baseline)
				}
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					model, err := LoadGGUFModelReadOnly(context.Background(), art, path, limits, opts, preferMmap)
					if err != nil {
						b.Fatal(err)
					}
					if err := model.Close(context.Background()); err != nil {
						b.Fatal(err)
					}
					samplePeak()
				}
				// ReportMetric setelah loop: ResetTimer mengosongkan metrik
				// yang didaftarkan sebelumnya.
				reportPeak()
				b.ReportMetric(float64(during.MappedBytes-baseline.MappedBytes), "mapped-bytes-est")
				b.ReportMetric(float64(during.OpenMappings-baseline.OpenMappings), "open-mappings-est")
				b.ReportMetric(float64(during.OutstandingHandles-baseline.OutstandingHandles), "handles-est")
				if report.ResidentAvailable {
					b.ReportMetric(float64(report.ResidentBytes), "resident-bytes-measured")
				}
			})
		}
	}
}
