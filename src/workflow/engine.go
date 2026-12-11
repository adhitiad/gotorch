package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
)

// Engine menjalankan definisi workflow. Zero value bukan konfigurasi yang
// disengaja; gunakan NewEngine. Engine aman untuk dipakai bersamaan oleh
// banyak Run.
type Engine struct {
	nextID atomic.Uint64
}

// NewEngine membuat engine workflow lokal in-process.
func NewEngine() *Engine { return &Engine{} }

// Run menjalankan satu definisi workflow secara in-process sampai selesai,
// gagal, atau dibatalkan. Run selalu mengembalikan ringkasan (termasuk pada
// kegagalan) bersama error yang membungkus penyebabnya bila run tidak
// selesai. Bila PauseAfterSteps terisi, Run berhenti dengan status paused;
// gunakan Start untuk mendapatkan state yang dapat di-resume.
func (e *Engine) Run(ctx context.Context, def *Definition, input any, opts RunOptions) (*Run, error) {
	run, _, err := e.execute(ctx, def, input, opts, nil, false)
	return run, err
}

// Start menjalankan workflow dan selalu mengembalikan RunState snapshot
// (paused, completed, atau failed) untuk checkpoint/resume.
func (e *Engine) Start(ctx context.Context, def *Definition, input any, opts RunOptions) (*Run, *RunState, error) {
	return e.execute(ctx, def, input, opts, nil, true)
}

// Resume melanjutkan workflow dari state checkpoint yang valid. Node yang
// sudah tercatat selesai/dilewati di state tidak dijalankan ulang; counter
// budget bersifat kumulatif dari state. Input workflow harus dipasok ulang
// oleh caller karena state tidak pernah menyimpannya.
func (e *Engine) Resume(ctx context.Context, def *Definition, input any, state *RunState, opts RunOptions) (*Run, *RunState, error) {
	if state == nil {
		return nil, nil, fmt.Errorf("%w: nil run state", errs.ErrInvalidArgument)
	}
	return e.execute(ctx, def, input, opts, state, true)
}

func (e *Engine) execute(ctx context.Context, def *Definition, input any, opts RunOptions, resume *RunState, wantState bool) (*Run, *RunState, error) {
	if ctx == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	if e == nil {
		e = NewEngine()
	}
	if err := def.Validate(); err != nil {
		return nil, nil, err
	}
	if err := opts.Budget.Validate(); err != nil {
		return nil, nil, err
	}
	if opts.PauseAfterSteps < 0 {
		return nil, nil, fmt.Errorf("%w: pause after steps must be non-negative", errs.ErrInvalidArgument)
	}

	tenantID := opts.TenantID
	principalTenant, principalPresent, terr := workflowTenantScope(ctx)
	if terr != nil {
		return nil, nil, terr
	}
	if principalPresent {
		if tenantID != "" && tenantID != string(principalTenant) {
			return nil, nil, fmt.Errorf("%w: run tenant does not match authenticated principal", errs.ErrTenantMismatch)
		}
		if !principalTenant.IsZero() {
			tenantID = string(principalTenant)
		}
	}
	if resume != nil {
		if err := resume.Validate(); err != nil {
			return nil, nil, err
		}
		if !resume.Resumable() {
			return nil, nil, fmt.Errorf("%w: run state %q status %q cannot be resumed", errs.ErrInvalidState, resume.RunID, resume.Status)
		}
		if resume.DefinitionName != def.Name || resume.DefinitionVersion != def.Version {
			return nil, nil, fmt.Errorf("%w: run state definition %q has %s/%s, workflow has %s/%s",
				errs.ErrInvalidState, resume.RunID, resume.DefinitionName, resume.DefinitionVersion, def.Name, def.Version)
		}
		if tenantID != "" && resume.TenantID != "" && tenantID != resume.TenantID {
			return nil, nil, fmt.Errorf("%w: %w: tenant mismatch for run %q", errs.ErrTenantMismatch, errs.ErrInvalidState, resume.RunID)
		}
		if principalPresent && resume.TenantID != string(principalTenant) {
			return nil, nil, fmt.Errorf("%w: %w: tenant mismatch for run %q", errs.ErrTenantMismatch, errs.ErrInvalidState, resume.RunID)
		}
		if tenantID == "" {
			tenantID = resume.TenantID
		}
	}

	runID := opts.ID
	if resume != nil {
		runID = resume.RunID
	} else if runID == "" {
		runID = fmt.Sprintf("run-%d", e.nextID.Add(1))
	}
	runCtx := ctx
	cancel := context.CancelFunc(nil)
	if opts.Budget.MaxElapsed > 0 {
		runCtx, cancel = context.WithTimeout(ctx, opts.Budget.MaxElapsed)
		defer cancel()
	}

	run := &Run{
		ID:                runID,
		DefinitionName:    def.Name,
		DefinitionVersion: def.Version,
		Status:            RunRunning,
	}
	st := &execState{
		run:            run,
		budget:         opts.Budget,
		onEvent:        opts.OnEvent,
		tenantID:       tenantID,
		effects:        opts.Effects,
		results:        map[string]any{},
		skipped:        map[string]bool{},
		records:        map[string]NodeRecord{},
		committedKeys:  map[string]bool{},
		checkpointOuts: wantState || opts.PauseAfterSteps > 0 || opts.CheckpointStore != nil,
	}
	if resume != nil {
		run.StepsExecuted = resume.StepsExecuted
		run.ModelCalls = resume.ModelCalls
		run.TokensUsed = resume.TokensUsed
		run.OutputBytes = resume.OutputBytes
		for id, rec := range resume.Records {
			st.records[id] = rec
			if rec.Status == NodeRecordSkipped {
				st.skipped[id] = true
				st.results[id] = nil
				continue
			}
			var value any
			if len(rec.Output) > 0 {
				if err := json.Unmarshal(rec.Output, &value); err != nil {
					return nil, nil, fmt.Errorf("%w: run state node %q output decode: %v", errs.ErrInvalidState, id, err)
				}
			}
			st.results[id] = value
		}
		st.committed = append(st.committed, resume.CommittedEffects...)
		for _, rec := range resume.CommittedEffects {
			st.committedKeys[rec.Key] = true
		}
		if st.effects != nil {
			st.effects.Restore(resume.CommittedEffects)
		}
	}
	startSteps := run.StepsExecuted

	byID := make(map[string]*Node, len(def.Nodes))
	for i := range def.Nodes {
		byID[def.Nodes[i].ID] = &def.Nodes[i]
	}
	order, err := TopologicalOrder(def)
	if err != nil {
		run.Status = RunFailed
		st.emitTerminal(RunFailed)
		return run, nil, err
	}

	saveCheckpoint := func(state *RunState) error {
		if opts.CheckpointStore == nil || state == nil {
			return nil
		}
		cp, err := state.Checkpoint()
		if err != nil {
			return err
		}
		return opts.CheckpointStore.Save(ctx, cp)
	}
	fail := func(err error) (*Run, *RunState, error) {
		if isContextError(err) {
			run.Status = RunCancelled
		} else {
			run.Status = RunFailed
		}
		st.emitTerminal(run.Status)
		state := st.snapshot(def, run.Status)
		if cerr := saveCheckpoint(state); cerr != nil {
			// Kegagalan menyimpan checkpoint tidak boleh hilang diam-diam:
			// pemanggil menerima error asli digabung error checkpoint agar
			// tidak mengira state tersebut dapat di-resume.
			return run, state, errors.Join(err, fmt.Errorf("save checkpoint: %w", cerr))
		}
		return run, state, err
	}
	pause := func() (*Run, *RunState, error) {
		run.Status = RunPaused
		st.emitRaw(TraceEvent{Phase: TracePaused, Step: st.stepsExecuted(), Category: EventCategoryNode, Reason: "paused"})
		state := st.snapshot(def, RunPaused)
		if err := saveCheckpoint(state); err != nil {
			run.Status = RunFailed
			st.emitTerminal(RunFailed)
			return run, state, err
		}
		return run, state, nil
	}
	shouldPause := func() bool {
		return opts.PauseAfterSteps > 0 &&
			st.stepsExecuted()-startSteps >= opts.PauseAfterSteps &&
			st.recordedCount() < len(def.Nodes)
	}
	storeRecord := func(node *Node, out any, skipped bool) error {
		if err := st.recordNode(node, out, skipped); err != nil {
			return &RunError{NodeID: node.ID, Err: err}
		}
		return nil
	}

	if opts.Budget.maxConcurrent() <= 1 {
		for _, id := range order {
			if _, done := st.records[id]; done {
				continue // sudah selesai pada segmen sebelumnya
			}
			if err := runCtx.Err(); err != nil {
				return fail(&RunError{Err: err})
			}
			node := byID[id]
			out, skipped, err := st.executeNode(runCtx, node, input)
			if err != nil {
				return fail(err)
			}
			if err := storeRecord(node, out, skipped); err != nil {
				return fail(err)
			}
			if shouldPause() {
				return pause()
			}
		}
	} else {
		maxConc64 := opts.Budget.maxConcurrent()
		if maxConc64 > int64(len(def.Nodes)) {
			maxConc64 = int64(len(def.Nodes))
		}
		maxConc := int(maxConc64)
		for _, level := range def.levels(order) {
			type slot struct {
				out      any
				skipped  bool
				err      error
				executed bool
			}
			slots := make([]slot, len(level))
			sem := make(chan struct{}, maxConc)
			var wg sync.WaitGroup
			for i, node := range level {
				if _, done := st.records[node.ID]; done {
					continue // sudah selesai pada segmen sebelumnya
				}
				wg.Add(1)
				go func(idx int, node *Node) {
					defer wg.Done()
					select {
					case sem <- struct{}{}:
					case <-runCtx.Done():
						slots[idx].err = &RunError{NodeID: node.ID, Err: runCtx.Err()}
						return
					}
					defer func() { <-sem }()
					out, skipped, err := st.executeNode(runCtx, node, input)
					slots[idx] = slot{out: out, skipped: skipped, err: err, executed: true}
				}(i, node)
			}
			wg.Wait()
			for i, slot := range slots {
				if slot.err != nil {
					return fail(slot.err)
				}
				if !slot.executed {
					continue
				}
				if err := storeRecord(level[i], slot.out, slot.skipped); err != nil {
					return fail(err)
				}
			}
			if shouldPause() {
				return pause()
			}
			if err := runCtx.Err(); err != nil {
				return fail(&RunError{Err: err})
			}
		}
	}

	dependedOn := make(map[string]bool)
	for i := range def.Nodes {
		for _, dep := range def.Nodes[i].DependsOn {
			dependedOn[dep] = true
		}
	}
	var sinks []string
	for _, id := range order {
		if !dependedOn[id] {
			sinks = append(sinks, id)
		}
	}
	if len(sinks) == 1 {
		run.Result = st.results[sinks[0]]
	} else {
		multi := make(map[string]any, len(sinks))
		for _, id := range sinks {
			multi[id] = st.results[id]
		}
		run.Result = multi
	}
	run.Status = RunCompleted
	finalState := st.snapshot(def, RunCompleted)
	if opts.CheckpointStore != nil {
		if err := opts.CheckpointStore.Delete(ctx, tenantID, run.ID); err != nil {
			return run, finalState, fmt.Errorf("delete checkpoint: %w", err)
		}
	}
	st.emitTerminal(RunCompleted)
	return run, finalState, nil
}
