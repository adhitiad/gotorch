package compiler

import (
	"context"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
)

// ExecutionMetrics adalah metrik satu run sesi. TransferBytes nol pada
// jalur CPU hari ini (tidak ada transfer antar-device); campo diisi dari
// byte input+output step non-CPU bila ada di masa depan. SyncTime adalah
// overhead engine di luar waktu kernel (total dikurangi jumlah waktu
// kernel, dijepit minimum nol; pada mode paralel jumlah kernel dapat
// melebihi waktu dinding sehingga SyncTime nol).
type ExecutionMetrics struct {
	Steps           int64            `json:"steps"`
	Dispatches      int64            `json:"dispatches"`
	TotalTime       time.Duration    `json:"total_ns"`
	KernelTime      time.Duration    `json:"kernel_ns"`
	SyncTime        time.Duration    `json:"sync_ns"`
	WorkspaceBytes  int64            `json:"workspace_bytes"`
	PeakWorkspace   int64            `json:"peak_workspace_bytes"`
	AllocationBytes int64            `json:"allocation_bytes"`
	PeakBytes       int64            `json:"peak_bytes"`
	TransferBytes   int64            `json:"transfer_bytes"`
	Queues          map[string]int64 `json:"queues"`
}

// SessionProfile adalah snapshot profil sesi yang machine-readable.
// Fase waktu dipisahkan eksplisit: CompileLast adalah kompilasi terakhir,
// ColdStart adalah run sukses pertama, Warmup adalah rata-rata run
// warm-up (sesuai WarmupRuns), dan SteadyState adalah median run
// setelah warm-up.
type SessionProfile struct {
	Name          string           `json:"name"`
	State         string           `json:"state"`
	PlansCompiled int64            `json:"plans_compiled"`
	CacheHits     int64            `json:"cache_hits"`
	FailedRuns    int64            `json:"failed_runs"`
	CompileLast   time.Duration    `json:"compile_last_ns"`
	CompileTotal  time.Duration    `json:"compile_total_ns"`
	Runs          int64            `json:"runs"`
	ColdStart     time.Duration    `json:"cold_start_ns"`
	Warmup        time.Duration    `json:"warmup_ns"`
	SteadyState   time.Duration    `json:"steady_state_ns"`
	LastRun       ExecutionMetrics `json:"last_run"`
}

// metricsExecutor membungkus executor dan mencatat metrik per-step yang
// aman konkuren (RunParallel dapat memanggil Execute secara konkuren).
type metricsExecutor struct {
	next   Executor
	values map[ValueID]*ValueInfo

	mu            sync.Mutex
	kernelTime    time.Duration
	dispatches    int64
	queues        map[string]int64
	workspaceSum  int64
	workspacePeak int64
	allocation    int64
	transfer      int64
}

func (m *metricsExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	start := time.Now()
	err := m.next.Execute(ctx, step, inputs, outputs)
	duration := time.Since(start)

	allocBytes := int64(0)
	transferBytes := int64(0)
	for _, outID := range step.Outputs {
		b := valuePlanBytes(m.values[outID])
		allocBytes += b
		if step.Metadata.Device.Kind != accelerator.DeviceKindCPU {
			transferBytes += b
		}
	}
	if step.Metadata.Device.Kind != accelerator.DeviceKindCPU {
		for _, inID := range step.Inputs {
			transferBytes += valuePlanBytes(m.values[inID])
		}
	}

	m.mu.Lock()
	m.kernelTime += duration
	m.dispatches++
	queue := step.Queue
	if queue == "" {
		queue = step.Metadata.Device.String()
	}
	m.queues[queue]++
	m.workspaceSum += step.Metadata.WorkspaceBytes
	if step.Metadata.WorkspaceBytes > m.workspacePeak {
		m.workspacePeak = step.Metadata.WorkspaceBytes
	}
	m.allocation += allocBytes
	m.transfer += transferBytes
	m.mu.Unlock()
	return err
}

// valuePlanBytes menghitung byte satu value dari metadata plan dengan
// pemeriksaan overflow. Value tak dikenal menghasilkan nol.
func valuePlanBytes(info *ValueInfo) int64 {
	if info == nil {
		return 0
	}
	elem, err := info.DType.Size()
	if err != nil || elem <= 0 {
		return 0
	}
	numel := int64(1)
	for _, dim := range info.Shape {
		if dim < 0 || numel > (1<<62)/maxInt64(dim, 1) {
			return 0
		}
		numel *= dim
	}
	if numel > (1<<62)/elem {
		return 0
	}
	return numel * elem
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
func cloneMetrics(m ExecutionMetrics) ExecutionMetrics {
	if m.Queues != nil {
		queues := make(map[string]int64, len(m.Queues))
		for k, v := range m.Queues {
			queues[k] = v
		}
		m.Queues = queues
	}
	return m
}
