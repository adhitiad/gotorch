// Package profiler menyajikan laporan execution plan, waktu operasi dan
// penggunaan memori. Paket ini mengamati eksekusi melalui decorator Executor
// dan tidak mengubah compiler, scheduler atau allocator.
package profiler

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

const (
	// LimitSteps membatasi jumlah langkah yang disimpan dalam satu laporan.
	LimitSteps = 4096
	// LimitValues membatasi jumlah nilai yang disimpan dalam satu laporan.
	LimitValues = 4096
	// LimitDetailBytes membatasi panjang pesan kesalahan dalam laporan.
	LimitDetailBytes = 256
	// LimitProblems membatasi jumlah catatan pembatas laporan.
	LimitProblems = 64

	// ProblemPlanTruncated menandakan plan atau rekaman dipotong.
	ProblemPlanTruncated = "plan_truncated"
	// ProblemMemoryEstimate menandakan angka memori berupa estimate statis.
	ProblemMemoryEstimate = "memory_estimate"
	// ProblemMemoryUnavailable menandakan snapshot memori tidak tersedia.
	ProblemMemoryUnavailable = "memory_unavailable"
	// ProblemBackendNameUnavailable menandakan hanya nama kind backend yang tersedia.
	ProblemBackendNameUnavailable = "backend_name_unavailable"
	// ProblemSequentialTiming menandakan waktu diukur dari eksekusi sekuensial.
	ProblemSequentialTiming = "sequential_timing"
)

// Problem adalah catatan pembatas yang tidak membatalkan laporan.
type Problem struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// MemorySnapshot adalah ringkasan penggunaan memori yang dapat diamati.
type MemorySnapshot struct {
	ActiveBytes   int64 `json:"active_bytes"`
	PeakBytes     int64 `json:"peak_bytes"`
	ActiveBuffers int64 `json:"active_buffers"`
}

// ValueReport adalah ringkasan satu nilai dalam execution plan.
type ValueReport struct {
	ID          int64   `json:"id"`
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	Bytes       int64   `json:"bytes"`
	Producer    int64   `json:"producer"`
	Consumers   []int64 `json:"consumers"`
	IsOutput    bool    `json:"is_output"`
	RefCount    int     `json:"ref_count"`
	AllocatorID int64   `json:"allocator_id"`
	LiveFrom    int64   `json:"live_from"`
	LiveTo      int64   `json:"live_to"`
}

// StepReport adalah ringkasan statis satu langkah execution plan.
type StepReport struct {
	Index       int     `json:"index"`
	ID          int64   `json:"id"`
	Op          string  `json:"op"`
	Backend     string  `json:"backend"`
	DType       string  `json:"dtype"`
	Layout      string  `json:"layout"`
	Inputs      []int64 `json:"inputs"`
	Outputs     []int64 `json:"outputs"`
	Bytes       int64   `json:"bytes"`
	AllocatorID int64   `json:"allocator_id"`
	LiveFrom    int64   `json:"live_from"`
	LiveTo      int64   `json:"live_to"`
}

// PlanReport adalah execution plan statis dengan estimate memori.
type PlanReport struct {
	GraphID       int64         `json:"graph_id"`
	MaxWorkers    int           `json:"max_workers"`
	Steps         []StepReport  `json:"steps"`
	Values        []ValueReport `json:"values"`
	TotalBytes    int64         `json:"total_bytes"`
	MaxAllocators int           `json:"max_allocators"`
	Problems      []Problem     `json:"problems"`
}

// TimedStep adalah hasil pengukuran satu eksekusi operasi.
type TimedStep struct {
	Index    int             `json:"index"`
	ID       int64           `json:"id"`
	Op       string          `json:"op"`
	Duration time.Duration   `json:"duration_ns"`
	Error    string          `json:"error,omitempty"`
	Before   *MemorySnapshot `json:"before,omitempty"`
	After    *MemorySnapshot `json:"after,omitempty"`
}

// RunReport menggabungkan plan statis dan hasil pengukuran runtime.
type RunReport struct {
	Plan     PlanReport    `json:"plan"`
	Steps    []TimedStep   `json:"steps"`
	Duration time.Duration `json:"duration_ns"`
	Errors   int           `json:"errors"`
	Problems []Problem     `json:"problems"`
}

// MemorySource menyediakan snapshot memori opsional untuk profiler.
type MemorySource interface {
	Snapshot() MemorySnapshot
}

// FuncSource menyesuaikan fungsi menjadi MemorySource.
type FuncSource func() MemorySnapshot

// Snapshot memanggil fungsi yang mendasarinya.
func (f FuncSource) Snapshot() MemorySnapshot {
	if f == nil {
		return MemorySnapshot{}
	}
	return f()
}

func backendName(kind int) string {
	switch kind {
	case 1:
		return "reference"
	case 2:
		return "simd"
	case 3:
		return "blas"
	case 4:
		// BackendKind GPU hanya terdefinisi pada build gotorch_gpu
		// (compute.BackendGPU = BackendBLAS + 1); int literal tetap benar
		// pada build tanpa tag tersebut.
		return "gpu"
	default:
		return "invalid"
	}
}

func valueBytes(elemBytes int64, dims []int64) (int64, error) {
	s, err := shape.New(dims...)
	if err != nil {
		return 0, err
	}
	count, err := s.Numel()
	if err != nil {
		return 0, err
	}
	if elemBytes > 0 && count > (int64(1)<<62)/elemBytes {
		return 0, fmt.Errorf("%w: value byte estimate overflows", errs.ErrInvalidArgument)
	}
	return count * elemBytes, nil
}

func cloneInt64(values []int64) []int64 {
	out := append([]int64(nil), values...)
	if out == nil {
		out = []int64{}
	}
	return out
}

func appendProblem(problems []Problem, code, message string) []Problem {
	if len(problems) >= LimitProblems {
		return problems
	}
	if message == "" {
		message = code
	}
	return append(problems, Problem{Code: code, Message: message})
}

func sortProblems(problems []Problem) {
	sort.Slice(problems, func(i, j int) bool {
		if problems[i].Code != problems[j].Code {
			return problems[i].Code < problems[j].Code
		}
		return problems[i].Message < problems[j].Message
	})
}

// Plan membuat laporan statis dari execution plan dan memory plan opsional.
// Memory plan dipakai hanya untuk allocator slot dan live range; angka byte
// dihitung ulang dari dtype dan shape.
func Plan(plan *compiler.ExecutionPlan, memoryPlan *compiler.MemoryPlan) (PlanReport, error) {
	report := PlanReport{
		Steps:    []StepReport{},
		Values:   []ValueReport{},
		Problems: []Problem{},
	}
	if plan == nil {
		return report, fmt.Errorf("%w: nil execution plan", errs.ErrInvalidArgument)
	}
	report.MaxWorkers = plan.MaxWorkers()
	report.GraphID = int64(plan.GraphID())
	if memoryPlan != nil {
		report.MaxAllocators = memoryPlan.MaxAllocators()
	}
	report.Problems = appendProblem(report.Problems, ProblemMemoryEstimate,
		"byte values are estimates from dtype element size and shape product")
	report.Problems = appendProblem(report.Problems, ProblemBackendNameUnavailable,
		"backend is a kind, not a concrete backend instance name")
	report.Problems = appendProblem(report.Problems, ProblemSequentialTiming,
		"ExecutionEngine.Run executes steps sequentially")

	steps := plan.Steps()
	if len(steps) > LimitSteps {
		steps = steps[:LimitSteps]
		report.Problems = appendProblem(report.Problems, ProblemPlanTruncated,
			fmt.Sprintf("execution plan truncated to %d steps", LimitSteps))
	}
	values := plan.Values()
	valueIDs := make([]int64, 0, len(values))
	for id := range values {
		valueIDs = append(valueIDs, int64(id))
	}
	sort.Slice(valueIDs, func(i, j int) bool { return valueIDs[i] < valueIDs[j] })
	if len(valueIDs) > LimitValues {
		valueIDs = valueIDs[:LimitValues]
		report.Problems = appendProblem(report.Problems, ProblemPlanTruncated,
			fmt.Sprintf("execution plan values truncated to %d entries", LimitValues))
	}

	for _, id := range valueIDs {
		info := values[compiler.ValueID(id)]
		if info == nil {
			continue
		}
		elemBytes, err := info.DType.Size()
		if err != nil {
			return PlanReport{}, fmt.Errorf("value %d dtype %s: %w", id, info.DType.String(), err)
		}
		byteCount, err := valueBytes(elemBytes, info.Shape)
		if err != nil {
			return PlanReport{}, fmt.Errorf("value %d: %w", id, err)
		}
		allocator := int64(-1)
		live := [2]int64{-1, -1}
		if memoryPlan != nil {
			allocator = memoryPlan.AllocatorID(info.ID)
			live = memoryPlan.LiveRange(info.ID)
		}
		consumers := make([]int64, 0, len(info.Consumers))
		for _, c := range info.Consumers {
			consumers = append(consumers, int64(c))
		}
		report.Values = append(report.Values, ValueReport{
			ID:          id,
			DType:       info.DType.String(),
			Shape:       cloneInt64(info.Shape),
			Bytes:       byteCount,
			Producer:    int64(info.Producer),
			Consumers:   consumers,
			IsOutput:    info.IsOutput,
			RefCount:    info.RefCount,
			AllocatorID: allocator,
			LiveFrom:    live[0],
			LiveTo:      live[1],
		})
		if byteCount > int64(1)<<62-report.TotalBytes {
			return PlanReport{}, fmt.Errorf("%w: total byte estimate overflows", errs.ErrInvalidArgument)
		}
		report.TotalBytes += byteCount
	}

	for i, step := range steps {
		byteCount := int64(0)
		elemBytes, err := step.Kernel.DType.Size()
		if err == nil {
			for _, id := range step.Outputs {
				if info := values[id]; info != nil {
					valueSize, valueErr := valueBytes(elemBytes, info.Shape)
					if valueErr != nil {
						return PlanReport{}, fmt.Errorf("step %d output %d: %w", step.ID, id, valueErr)
					}
					byteCount += valueSize
				}
			}
		}
		allocator := int64(-1)
		live := [2]int64{-1, -1}
		if len(step.Outputs) > 0 && memoryPlan != nil {
			allocator = memoryPlan.AllocatorID(step.Outputs[0])
			live = memoryPlan.LiveRange(step.Outputs[0])
		}
		inputs := make([]int64, 0, len(step.Inputs))
		for _, id := range step.Inputs {
			inputs = append(inputs, int64(id))
		}
		outputs := make([]int64, 0, len(step.Outputs))
		for _, id := range step.Outputs {
			outputs = append(outputs, int64(id))
		}
		report.Steps = append(report.Steps, StepReport{
			Index:       i,
			ID:          int64(step.ID),
			Op:          string(step.Op),
			Backend:     backendName(int(step.Backend)),
			DType:       step.Kernel.DType.String(),
			Layout:      step.Kernel.Layout.String(),
			Inputs:      inputs,
			Outputs:     outputs,
			Bytes:       byteCount,
			AllocatorID: allocator,
			LiveFrom:    live[0],
			LiveTo:      live[1],
		})
	}
	sortProblems(report.Problems)
	return report, nil
}

type timedExecutor struct {
	next      compiler.Executor
	plan      PlanReport
	mu        sync.Mutex
	steps     []TimedStep
	memory    MemorySource
	index     map[compiler.NodeID]int
	problems  []Problem
	truncated bool
}

// Executor membungkus compiler.Executor untuk mencatat durasi dan perubahan
// memori per langkah. Laporan yang dikembalikan adalah salinan aman.
type Executor struct {
	inner *timedExecutor
}

// NewExecutor membuat decorator profiler. next tidak boleh nil.
func NewExecutor(next compiler.Executor, plan PlanReport, memory MemorySource) (*Executor, error) {
	if next == nil {
		return nil, fmt.Errorf("%w: nil executor", errs.ErrInvalidArgument)
	}
	index := make(map[compiler.NodeID]int, len(plan.Steps))
	for _, step := range plan.Steps {
		index[compiler.NodeID(step.ID)] = step.Index
	}
	inner := &timedExecutor{
		next:     next,
		plan:     plan,
		steps:    make([]TimedStep, 0, len(plan.Steps)),
		memory:   memory,
		index:    index,
		problems: append([]Problem(nil), plan.Problems...),
	}
	if memory == nil {
		inner.problems = appendProblem(inner.problems, ProblemMemoryUnavailable,
			"no memory source was supplied")
	}
	sortProblems(inner.problems)
	return &Executor{inner: inner}, nil
}

// Execute mengukur satu operasi lalu meneruskan panggilan ke executor asli.
func (e *Executor) Execute(ctx context.Context, step *compiler.ExecutionStep, inputs map[compiler.ValueID]any, outputs map[compiler.ValueID]any) error {
	if e == nil || e.inner == nil {
		return fmt.Errorf("%w: nil profiler executor", errs.ErrInvalidArgument)
	}
	if step == nil {
		return fmt.Errorf("%w: nil execution step", errs.ErrInvalidArgument)
	}
	inner := e.inner
	index := -1
	if mapped, ok := inner.index[step.ID]; ok {
		index = mapped
	}
	before := snapshotMemory(inner.memory)
	start := time.Now()
	err := inner.next.Execute(ctx, step, inputs, outputs)
	duration := time.Since(start)
	after := snapshotMemory(inner.memory)
	record := TimedStep{
		Index:    index,
		ID:       int64(step.ID),
		Op:       string(step.Op),
		Duration: duration,
		Before:   before,
		After:    after,
	}
	if err != nil {
		record.Error = truncate(err.Error(), LimitDetailBytes)
	}
	inner.mu.Lock()
	if len(inner.steps) < LimitSteps {
		inner.steps = append(inner.steps, record)
	} else {
		inner.truncated = true
	}
	inner.mu.Unlock()
	return err
}

func snapshotMemory(source MemorySource) *MemorySnapshot {
	if source == nil {
		return nil
	}
	snapshot := source.Snapshot()
	return &snapshot
}

func truncate(value string, limit int) string {
	if len(value) <= limit {
		return value
	}
	return value[:limit]
}

// Report mengembalikan salinan hasil pengukuran hingga saat ini.
func (e *Executor) Report() RunReport {
	if e == nil || e.inner == nil {
		return RunReport{
			Plan:     PlanReport{Steps: []StepReport{}, Values: []ValueReport{}, Problems: []Problem{}},
			Steps:    []TimedStep{},
			Problems: []Problem{},
		}
	}
	inner := e.inner
	inner.mu.Lock()
	steps := append([]TimedStep(nil), inner.steps...)
	if steps == nil {
		steps = []TimedStep{}
	}
	truncated := inner.truncated
	inner.mu.Unlock()

	total := time.Duration(0)
	failures := 0
	for _, step := range steps {
		total += step.Duration
		if step.Error != "" {
			failures++
		}
	}
	problems := append([]Problem(nil), inner.problems...)
	if truncated {
		problems = appendProblem(problems, ProblemPlanTruncated,
			fmt.Sprintf("profiler records truncated to %d steps", LimitSteps))
	}
	sortProblems(problems)
	return RunReport{
		Plan:     clonePlan(inner.plan),
		Steps:    steps,
		Duration: total,
		Errors:   failures,
		Problems: problems,
	}
}

func clonePlan(report PlanReport) PlanReport {
	clone := report
	clone.Steps = append([]StepReport(nil), report.Steps...)
	if clone.Steps == nil {
		clone.Steps = []StepReport{}
	}
	clone.Values = append([]ValueReport(nil), report.Values...)
	if clone.Values == nil {
		clone.Values = []ValueReport{}
	}
	clone.Problems = append([]Problem(nil), report.Problems...)
	if clone.Problems == nil {
		clone.Problems = []Problem{}
	}
	for i := range clone.Steps {
		clone.Steps[i].Inputs = cloneInt64(report.Steps[i].Inputs)
		clone.Steps[i].Outputs = cloneInt64(report.Steps[i].Outputs)
	}
	for i := range clone.Values {
		clone.Values[i].Shape = cloneInt64(report.Values[i].Shape)
		clone.Values[i].Consumers = cloneInt64(report.Values[i].Consumers)
	}
	return clone
}
