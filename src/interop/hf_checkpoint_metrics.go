package interop

import (
	"runtime"
	"time"

	"github.com/adhitiad/gotorch/src/storage"
)

// CheckpointLoadPhase mengidentifikasi satu fase pengukuran muat
// checkpoint. Urutan fase pada jalur FromDirectory adalah index_parse,
// tensor_mapping, shard_reads, conversion, binding.
type CheckpointLoadPhase string

const (
	CheckpointPhaseIndexParse    CheckpointLoadPhase = "index_parse"
	CheckpointPhaseTensorMapping CheckpointLoadPhase = "tensor_mapping"
	CheckpointPhaseShardReads    CheckpointLoadPhase = "shard_reads"
	CheckpointPhaseConversion    CheckpointLoadPhase = "conversion"
	CheckpointPhaseBinding       CheckpointLoadPhase = "binding"
)

// String mengembalikan nama kanonik fase muat.
func (p CheckpointLoadPhase) String() string { return string(p) }

// CheckpointLoadPhaseMetric adalah pengukuran satu fase muat:
// durasi dinding, heap Go hidup setelah fase selesai (sampel batas
// fase, bukan puncak intra-fase), RSS proses setelah fase selesai
// (0 bila platform tidak menyediakannya), dan delta alokasi kumulatif
// runtime selama fase. Nilai heap/RSS adalah observasi proses, bukan
// deterministik antar-run.
type CheckpointLoadPhaseMetric struct {
	Phase              CheckpointLoadPhase `json:"phase"`
	DurationNanos      int64               `json:"duration_nanos"`
	HeapAllocAfter     uint64              `json:"heap_alloc_after_bytes"`
	ResidentAfterBytes int64               `json:"resident_after_bytes"`
	AllocDeltaBytes    uint64              `json:"alloc_delta_bytes"`
}

// CheckpointLoadMetrics adalah daftar metrik fase satu kali muat yang
// berhasil, dalam urutan eksekusi.
type CheckpointLoadMetrics struct {
	Phases []CheckpointLoadPhaseMetric `json:"phases"`
}

type checkpointMetricsCollector struct {
	enabled   bool
	phases    []CheckpointLoadPhaseMetric
	active    CheckpointLoadPhase
	hasActive bool
	startedAt time.Time
	startMem  runtime.MemStats
}

func newCheckpointMetricsCollector(enabled bool) *checkpointMetricsCollector {
	return &checkpointMetricsCollector{enabled: enabled}
}

func (c *checkpointMetricsCollector) begin(phase CheckpointLoadPhase) {
	if c == nil || !c.enabled {
		return
	}
	if c.hasActive && c.active == phase {
		return
	}
	c.finish()
	c.active = phase
	c.hasActive = true
	c.startedAt = time.Now()
	runtime.ReadMemStats(&c.startMem)
}

func (c *checkpointMetricsCollector) finish() {
	if c == nil || !c.enabled || !c.hasActive {
		return
	}
	var endMem runtime.MemStats
	runtime.ReadMemStats(&endMem)
	resident, residentErr := storage.ResidentBytes()
	if residentErr != nil {
		resident = 0
	}
	c.phases = append(c.phases, CheckpointLoadPhaseMetric{
		Phase:              c.active,
		DurationNanos:      time.Since(c.startedAt).Nanoseconds(),
		HeapAllocAfter:     endMem.HeapAlloc,
		ResidentAfterBytes: resident,
		AllocDeltaBytes:    endMem.TotalAlloc - c.startMem.TotalAlloc,
	})
	c.hasActive = false
}

func (c *checkpointMetricsCollector) snapshot() *CheckpointLoadMetrics {
	if c == nil || !c.enabled {
		return nil
	}
	c.finish()
	return &CheckpointLoadMetrics{Phases: append([]CheckpointLoadPhaseMetric(nil), c.phases...)}
}

func checkpointPhaseMetric(phase CheckpointLoadPhase, startedAt time.Time, startMem runtime.MemStats) CheckpointLoadPhaseMetric {
	var endMem runtime.MemStats
	runtime.ReadMemStats(&endMem)
	resident, residentErr := storage.ResidentBytes()
	if residentErr != nil {
		resident = 0
	}
	return CheckpointLoadPhaseMetric{
		Phase:              phase,
		DurationNanos:      time.Since(startedAt).Nanoseconds(),
		HeapAllocAfter:     endMem.HeapAlloc,
		ResidentAfterBytes: resident,
		AllocDeltaBytes:    endMem.TotalAlloc - startMem.TotalAlloc,
	}
}
