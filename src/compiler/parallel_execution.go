package compiler

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// RunParallel executes the plan with bounded parallel scheduling: steps
// whose dependencies have all completed run concurrently, at most
// plan.MaxWorkers() at a time. Scheduling is wave-based (level-synchronous):
// each wave executes the currently-ready steps in groups of at most
// MaxWorkers goroutines, waits for the group, then releases dependents.
// Side-effect steps additionally keep their relative plan order through
// explicit scheduling edges, so observable effect ordering is preserved.
//
// RunParallel requires the Executor to be safe for concurrent Execute calls;
// CPUExecutor satisfies this once LoadConstants has finished (plan, registry,
// and constants are read-only during execution). Use Run for executors that
// are not concurrency-safe. Results are sent per completed wave group in
// plan order. Cancellation stops new groups from starting and cancels the
// derived context handed to in-flight steps; the first step error (in plan
// order within its group) is returned wrapped with step context.
//
// Resource bounds are explicit: at most MaxWorkers goroutines run executor
// code concurrently, ready bookkeeping is O(number of steps), and step
// results are retained until the run returns (same lifetime as serial Run).
func (e *ExecutionEngine) RunParallel(ctx context.Context, results chan<- ExecutionResult) error {
	_, err := e.runParallel(ctx, results)
	return err
}

func (e *ExecutionEngine) runParallel(ctx context.Context, results chan<- ExecutionResult) (map[ValueID]any, error) {
	if e == nil || e.plan == nil {
		return nil, fmt.Errorf("%w: nil engine", errs.ErrInvalidArgument)
	}
	if e.executor == nil {
		return nil, fmt.Errorf("%w: nil executor", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	steps := e.plan.Steps()
	if len(steps) == 0 {
		e.outputs = make(map[ValueID]any)
		for id, val := range e.inputs {
			e.outputs[id] = val
		}
		return e.outputs, nil
	}
	indexByID := make(map[NodeID]int, len(steps))
	for i, step := range steps {
		indexByID[step.ID] = i
	}
	// Dependensi data dari plan ditambah rantai urutan side-effect antar
	// step side-effect berurutan dalam urutan plan.
	indegree := make([]int, len(steps))
	dependents := make([][]int, len(steps))
	edgeSets := make([]map[int]bool, len(steps))
	for i := range steps {
		edgeSets[i] = make(map[int]bool)
	}
	addEdge := func(from, to int) {
		if from == to || edgeSets[to][from] {
			return
		}
		edgeSets[to][from] = true
		indegree[to]++
		dependents[from] = append(dependents[from], to)
	}
	for i, step := range steps {
		for _, depID := range step.Dependencies {
			if depIdx, ok := indexByID[depID]; ok {
				addEdge(depIdx, i)
			}
		}
	}
	prevSideEffect := -1
	for i, step := range steps {
		if step.SideEffects {
			if prevSideEffect >= 0 {
				addEdge(prevSideEffect, i)
			}
			prevSideEffect = i
		}
	}

	workers := e.plan.MaxWorkers()
	if workers < 1 {
		workers = 1
	}
	if workers > len(steps) {
		workers = len(steps)
	}
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	stepResults := make(map[ValueID]any, len(e.inputs)+len(steps))
	for id, val := range e.inputs {
		stepResults[id] = val
	}
	fail := func(err error) (map[ValueID]any, error) {
		e.closeProducedTensors(stepResults)
		return nil, err
	}
	started := make([]bool, len(steps))
	remaining := len(steps)
	for remaining > 0 {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		var ready []int
		for i := range steps {
			if !started[i] && indegree[i] == 0 {
				ready = append(ready, i)
			}
		}
		if len(ready) == 0 {
			return fail(fmt.Errorf("%w: execution plan dependencies contain a cycle", errs.ErrInvalidGraph))
		}
		for groupStart := 0; groupStart < len(ready); groupStart += workers {
			groupEnd := groupStart + workers
			if groupEnd > len(ready) {
				groupEnd = len(ready)
			}
			group := ready[groupStart:groupEnd]

			// Snapshot input per step di goroutine utama sebelum group
			// berjalan agar tidak ada akses konkuren ke stepResults.
			inputsByStep := make([]map[ValueID]any, len(group))
			for gi, idx := range group {
				inputs := make(map[ValueID]any, len(steps[idx].Inputs))
				for _, inID := range steps[idx].Inputs {
					val, ok := stepResults[inID]
					if !ok {
						return fail(fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, steps[idx].ID, inID))
					}
					inputs[inID] = val
				}
				if len(steps[idx].Inputs) == 0 {
					for _, outID := range steps[idx].Outputs {
						if val, ok := stepResults[outID]; ok {
							inputs[outID] = val
						}
					}
				}
				inputsByStep[gi] = inputs
			}

			type outcome struct {
				outputs map[ValueID]any
				err     error
			}
			outcomes := make([]outcome, len(group))
			var wg sync.WaitGroup
			for gi, idx := range group {
				stepCopy := steps[idx]
				inputs := inputsByStep[gi]
				wg.Add(1)
				go func(gi int, step ExecutionStep, inputs map[ValueID]any) {
					defer wg.Done()
					outputs := make(map[ValueID]any, len(step.Outputs))
					outcomes[gi].err = e.executor.Execute(runCtx, &step, inputs, outputs)
					outcomes[gi].outputs = outputs
				}(gi, stepCopy, inputs)
			}
			wg.Wait()

			// Error pertama dalam urutan plan di dalam group menang;
			// cancellation diturunkan ke semua pekerjaan yang tersisa.
			for gi, idx := range group {
				if outcomes[gi].err != nil {
					cancel()
					// Gabungkan output semua step segrup (termasuk yang
					// berhasil) agar fail menutup tensor produksinya juga.
					for gj := range group {
						for outID, val := range outcomes[gj].outputs {
							stepResults[outID] = val
						}
					}
					return fail(fmt.Errorf("%w: step %d (%s): %w", errs.ErrInvalidArgument, steps[idx].ID, steps[idx].Op, outcomes[gi].err))
				}
			}
			for gi, idx := range group {
				for outID, val := range outcomes[gi].outputs {
					stepResults[outID] = val
				}
				started[idx] = true
				remaining--
				for _, dependent := range dependents[idx] {
					indegree[dependent]--
				}
			}
			if results != nil {
				for _, idx := range group {
					select {
					case results <- ExecutionResult{StepID: steps[idx].ID, Outputs: steps[idx].Outputs, Err: nil}:
					case <-ctx.Done():
						return fail(ctx.Err())
					}
				}
			}
			if err := ctx.Err(); err != nil {
				return fail(err)
			}
		}
	}
	e.outputs = stepResults
	return stepResults, nil
}
