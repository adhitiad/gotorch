package observability

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// MetricSnapshot adalah salinan satu series untuk inspeksi/export.
// Histogram memakai Count/Sum/BucketBounds/BucketCounts; BucketCounts
// sepanjang BucketBounds+1 dengan elemen terakhir adalah overflow +Inf
// implisit. Counter dan gauge memakai Value.
type MetricSnapshot struct {
	Name        string            `json:"name"`
	Kind        MetricKind        `json:"kind"`
	Description string            `json:"description,omitempty"`
	Unit        string            `json:"unit,omitempty"`
	Labels      map[string]string `json:"labels,omitempty"`
	Value       float64           `json:"value,omitempty"`
	Count       uint64            `json:"count,omitempty"`
	Sum         float64           `json:"sum,omitempty"`
	// BucketBounds adalah batas atas finite terurut; BucketCounts[i]
	// adalah jumlah sampel pada bucket ke-i, elemen terakhir +Inf.
	BucketBounds []float64 `json:"bucket_bounds,omitempty"`
	BucketCounts []uint64  `json:"bucket_counts,omitempty"`
}

// Snapshot adalah salinan deterministik terurut seluruh series. Snapshot
// tidak membawa timestamp; waktu pengambilan adalah urusan eksportir.
type Snapshot struct {
	Metrics []MetricSnapshot `json:"metrics"`
}

// Snapshot mengembalikan salinan dalam seluruh series saat ini, terurut
// nama metrik lalu kode label kanonis. Mengubah hasil tidak memengaruhi
// registry.
func (r *Registry) Snapshot() Snapshot {
	snap := Snapshot{Metrics: []MetricSnapshot{}}
	if r == nil {
		return snap
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	ordered := make([]*metricSeries, 0, len(r.series))
	for _, s := range r.series {
		ordered = append(ordered, s)
	}
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].name != ordered[j].name {
			return ordered[i].name < ordered[j].name
		}
		return ordered[i].keyLabels < ordered[j].keyLabels
	})
	for _, s := range ordered {
		def := r.definitions[s.name]
		labels := make(map[string]string, len(s.labels))
		for k, v := range s.labels {
			labels[k] = v
		}
		ms := MetricSnapshot{
			Name:        s.name,
			Kind:        s.kind,
			Description: def.public.Description,
			Unit:        def.public.Unit,
			Labels:      labels,
		}
		if s.kind == MetricKindHistogram {
			ms.Count = s.count
			ms.Sum = s.sum
			ms.BucketBounds = append([]float64(nil), def.public.Buckets...)
			ms.BucketCounts = append([]uint64(nil), s.bucketCounts...)
		} else {
			ms.Value = s.value
		}
		snap.Metrics = append(snap.Metrics, ms)
	}
	return snap
}

// RegistryStats adalah ringkasan batas dan penolakan registry.
type RegistryStats struct {
	Definitions    int    `json:"definitions"`
	Series         int    `json:"series"`
	MaxSeries      int    `json:"max_series"`
	MaxDefinitions int    `json:"max_definitions"`
	RejectedSeries uint64 `json:"rejected_series"`
}

// Stats mengembalikan statistik batas registry saat ini.
func (r *Registry) Stats() RegistryStats {
	if r == nil {
		return RegistryStats{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	return RegistryStats{
		Definitions:    len(r.definitions),
		Series:         len(r.series),
		MaxSeries:      r.maxSeries,
		MaxDefinitions: r.maxDefinitions,
		RejectedSeries: r.rejectedSeries,
	}
}

// Export mengirim snapshot saat ini ke exporter opsional. Exporter nil
// atau registry nil adalah no-op sukses: runtime berfungsi penuh tanpa
// exporter. Snapshot disalin di bawah kunci, lalu exporter dipanggil
// tanpa kunci terpegang agar exporter lambat tidak memblokir pencatatan.
func (r *Registry) Export(ctx context.Context, exporter Exporter) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if r == nil || exporter == nil {
		return nil
	}
	return exporter.Export(ctx, r.Snapshot())
}
