package compiler

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Run mengeksekusi artefak terkompilasi dengan input yang diberikan dan
// mengembalikan tensor output per value OpOutput beserta metrik run.
// Kepemilikan tensor output berpindah ke pemanggil. Pembatalan konteks
// menghentikan run tanpa mengekspos output parsial.
func (s *Session) Run(ctx context.Context, compiled *CompiledGraph, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, ExecutionMetrics, error) {
	if s == nil || compiled == nil || compiled.Plan == nil {
		return nil, ExecutionMetrics{}, fmt.Errorf("%w: session and compiled plan are required", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, ExecutionMetrics{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	registry, slotPool, err := s.beginOp()
	if err != nil {
		return nil, ExecutionMetrics{}, err
	}
	defer s.active.Done()
	if err := ctx.Err(); err != nil {
		s.recordFailedRun()
		return nil, ExecutionMetrics{}, err
	}
	g := compiled.Graph
	if g != nil && compiled.Plan.GraphID() != g.GraphID() {
		return nil, ExecutionMetrics{}, fmt.Errorf("%w: compiled plan graph %d does not match graph %d", errs.ErrInvalidArgument, compiled.Plan.GraphID(), g.GraphID())
	}

	exec, err := NewCPUExecutor(compiled.Plan, registry)
	if err != nil {
		return nil, ExecutionMetrics{}, err
	}
	if compiled.Memory != nil {
		// Pool bersama sesi membuat template slot bertahan antar-run;
		// lease tetap per-run dan dikembalikan saat executor ditutup.
		exec.withSharedSlotPool(slotPool)
		if _, err := exec.WithMemoryPlan(compiled.Memory); err != nil {
			_ = exec.Close()
			s.recordFailedRun()
			return nil, ExecutionMetrics{}, fmt.Errorf("attach memory plan: %w", err)
		}
	}
	if g != nil {
		if err := exec.LoadConstants(g); err != nil {
			_ = exec.Close()
			s.recordFailedRun()
			return nil, ExecutionMetrics{}, err
		}
	}
	metrics := &metricsExecutor{
		next:   exec,
		values: compiled.Plan.Values(),
		queues: make(map[string]int64),
	}
	engine := NewExecutionEngine(compiled.Plan, metrics)
	for id, v := range inputs {
		engine.SetInputValue(id, v)
	}
	var seeded []*tensor.Tensor
	cleanupSeeded := func(keep map[*tensor.Tensor]bool) {
		for _, t := range seeded {
			if t != nil && !keep[t] {
				_ = t.Close()
			}
		}
	}
	if g != nil {
		for _, vid := range g.SortedValueIDs() {
			if _, ok := inputs[vid]; ok {
				continue
			}
			data, ok := g.GetConstantValue(vid)
			if !ok {
				continue
			}
			v, ok := g.Value(vid)
			if !ok {
				continue
			}
			t, err := constantTensor(v.DType, v.Shape, data)
			if err != nil {
				cleanupSeeded(nil)
				_ = exec.Close()
				s.recordFailedRun()
				return nil, ExecutionMetrics{}, fmt.Errorf("constant value %d: %w", vid, err)
			}
			seeded = append(seeded, t)
			engine.SetInputValue(vid, t)
		}
	}

	start := time.Now()
	var runErr error
	if s.cfg.Parallel && compiled.Plan.MaxWorkers() > 1 {
		runErr = engine.RunParallel(ctx, nil)
	} else {
		runErr = engine.Run(ctx, nil)
	}
	total := time.Since(start)
	if runErr != nil {
		cleanupSeeded(nil)
		_ = exec.Close()
		s.recordFailedRun()
		return nil, ExecutionMetrics{}, runErr
	}

	var outs map[ValueID]*tensor.Tensor
	if g != nil {
		outs = collectEngineTensorOutputs(g, engine)
	} else {
		outs = make(map[ValueID]*tensor.Tensor)
		for id, v := range engine.Outputs() {
			if tv, ok := v.(*tensor.Tensor); ok {
				outs[id] = tv
			}
		}
	}
	keep := make(map[*tensor.Tensor]bool, len(outs))
	for _, t := range outs {
		keep[t] = true
	}
	cleanupSeeded(keep)
	for _, t := range exec.constants {
		if t != nil && !keep[t] {
			_ = t.Close()
		}
	}
	exec.constants = nil
	_ = exec.Close()

	syncTime := total - metrics.kernelTime
	if syncTime < 0 {
		syncTime = 0
	}
	result := ExecutionMetrics{
		Steps:           metrics.dispatches,
		Dispatches:      metrics.dispatches,
		TotalTime:       total,
		KernelTime:      metrics.kernelTime,
		SyncTime:        syncTime,
		WorkspaceBytes:  metrics.workspaceSum,
		PeakWorkspace:   metrics.workspacePeak,
		AllocationBytes: metrics.allocation,
		TransferBytes:   metrics.transfer,
		Queues:          metrics.queues,
	}
	if compiled.Memory != nil {
		result.PeakBytes = compiled.Memory.PeakBytes()
	}

	s.mu.Lock()
	s.totalRuns++
	if len(s.runDurations) < 4096 {
		s.runDurations = append(s.runDurations, total)
	}
	s.lastMetrics = cloneMetrics(result)
	s.mu.Unlock()
	return outs, result, nil
}
