package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// invokeNodeHandler menjalankan Node.Handler dengan pemulihan panic:
// handler adalah kode aplikasi yang dapat panic atas input apa pun, dan
// executeNode berjalan di goroutine engine (paralel/stream) sehingga
// panic yang tidak dipulihkan membunuh seluruh proses tanpa jalur
// pemulihan bagi pemanggil. Panic diubah menjadi error
// ErrInvalidState yang kemudian dibungkus *RunError oleh pemanggil,
// konsisten dengan perlakuan panic handler di rag/data loader.
func invokeNodeHandler(node *Node, ctx context.Context, in NodeInput) (value any, err error) {
	defer func() {
		if p := recover(); p != nil {
			value = nil
			err = fmt.Errorf("%w: node %s handler panic: %v", errs.ErrInvalidState, node.ID, p)
		}
	}()
	return node.Handler(ctx, in)
}

type execState struct {
	mu             sync.Mutex
	run            *Run
	budget         Budget
	onEvent        func(TraceEvent)
	tenantID       string
	effects        *EffectRegistry
	seq            int64
	results        map[string]any
	skipped        map[string]bool
	records        map[string]NodeRecord
	committed      []EffectRecord
	committedKeys  map[string]bool
	checkpointOuts bool
}

func (st *execState) emit(node *Node, phase TracePhase, step int64, iteration int) {
	st.emitCategorized(node, phase, step, iteration, EventCategoryNode, "")
}

func (st *execState) emitCategorized(node *Node, phase TracePhase, step int64, iteration int, category, reason string) {
	event := TraceEvent{
		NodeID:    node.ID,
		Kind:      node.Kind,
		Phase:     phase,
		Step:      step,
		Iteration: iteration,
		Category:  category,
		Reason:    reason,
	}
	st.emitRaw(event)
}

func (st *execState) emitBudget(node *Node, step int64, iteration int) {
	st.emitCategorized(node, TraceError, step, iteration, EventCategoryBudget, "budget_exceeded")
}

func (st *execState) emitRaw(event TraceEvent) {
	st.mu.Lock()
	st.seq++
	event.Seq = st.seq
	event.RunID = st.run.ID
	st.run.Trace = append(st.run.Trace, event)
	cb := st.onEvent
	st.mu.Unlock()
	if cb != nil {
		cb(event)
	}
}

func (st *execState) emitTerminal(status RunStatus) {
	st.mu.Lock()
	step := st.run.StepsExecuted
	st.mu.Unlock()
	st.emitRaw(TraceEvent{Phase: TraceTerminal, Step: step, Category: EventCategoryTerminal, Reason: string(status)})
}

func (st *execState) snapshotInputs(node *Node) map[string]any {
	st.mu.Lock()
	defer st.mu.Unlock()
	inputs := make(map[string]any, len(node.DependsOn))
	for _, dep := range node.DependsOn {
		inputs[dep] = st.results[dep] // nil untuk dependensi yang dilewati
	}
	return inputs
}

func (st *execState) conditionValue(id string) (any, bool) {
	st.mu.Lock()
	defer st.mu.Unlock()
	v, ok := st.results[id]
	return v, ok && !st.skipped[id]
}

func (st *execState) peekStep() int64 {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.run.StepsExecuted + 1
}

func (st *execState) stepsExecuted() int64 {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.run.StepsExecuted
}

func (st *execState) recordedCount() int {
	st.mu.Lock()
	defer st.mu.Unlock()
	return len(st.records)
}

// recordNode mencatat hasil satu node ke state internal (dan mencetak
// output mentah bila checkpointing aktif).
func (st *execState) recordNode(node *Node, out any, skipped bool) error {
	st.mu.Lock()
	defer st.mu.Unlock()
	rec := NodeRecord{Status: NodeRecordCompleted, Step: st.run.StepsExecuted, Iterations: 1}
	if node.Repeat != nil {
		rec.Iterations = node.Repeat.Count
	}
	if skipped {
		rec.Status = NodeRecordSkipped
	}
	if st.checkpointOuts && !skipped {
		raw, err := json.Marshal(out)
		if err != nil {
			return fmt.Errorf("node %q output is not checkpointable: %w", node.ID, err)
		}
		rec.Output = raw
	}
	if st.records == nil {
		st.records = map[string]NodeRecord{}
	}
	st.records[node.ID] = rec
	st.results[node.ID] = out
	st.skipped[node.ID] = skipped
	return nil
}

// snapshot membangun RunState dari kondisi engine saat ini.
func (st *execState) snapshot(def *Definition, status RunStatus) *RunState {
	st.mu.Lock()
	defer st.mu.Unlock()
	state := &RunState{
		SchemaVersion:     CheckpointSchemaVersion,
		RunID:             st.run.ID,
		TenantID:          st.tenantID,
		DefinitionName:    def.Name,
		DefinitionVersion: def.Version,
		Status:            status,
		Records:           make(map[string]NodeRecord, len(st.records)),
		CommittedEffects:  append([]EffectRecord(nil), st.committed...),
		StepsExecuted:     st.run.StepsExecuted,
		ModelCalls:        st.run.ModelCalls,
		TokensUsed:        st.run.TokensUsed,
		OutputBytes:       st.run.OutputBytes,
	}
	for id, rec := range st.records {
		rec.Output = append(json.RawMessage(nil), rec.Output...)
		state.Records[id] = rec
	}
	return state
}

// effectCommitted melaporkan apakah efek sudah commit, baik di registry
// eksternal (opts.Effects) maupun di record checkpoint yang direstore.
// Tanpa pemeriksaan committedKeys, resume tanpa opts.Effects menjalankan
// ulang handler berside-effect yang efeknya sudah ter-commit.
func (st *execState) effectCommitted(key string) bool {
	st.mu.Lock()
	committed := st.committedKeys[key]
	st.mu.Unlock()
	if committed {
		return true
	}
	return st.effects != nil && st.effects.Has(key)
}

func (st *execState) commitEffect(key, nodeID string, iteration int) {
	st.mu.Lock()
	if st.committedKeys == nil {
		st.committedKeys = map[string]bool{}
	}
	if !st.committedKeys[key] {
		st.committedKeys[key] = true
		st.committed = append(st.committed, EffectRecord{Key: key, NodeID: nodeID, Iteration: iteration})
	}
	st.mu.Unlock()
	if st.effects != nil {
		st.effects.Commit(key)
	}
}

func budgetError(nodeID string, step int64, format string, args ...any) *RunError {
	return &RunError{NodeID: nodeID, Step: step, Err: fmt.Errorf("%w: %s", errs.ErrResourceExhausted, fmt.Sprintf(format, args...))}
}

func estimateOutputBytes(value any) int64 {
	if value == nil {
		return 0
	}
	if encoded, err := json.Marshal(value); err == nil {
		return int64(len(encoded))
	}
	return int64(len(fmt.Sprintf("%#v", value)))
}

// executeNode menjalankan satu node (termasuk iterasi Repeat) dan
// mengembalikan output akhir beserta status skipped. Step dan model call
// direservasi secara atomik sebelum handler jalan, sehingga budget tetap
// ditegakkan walau beberapa node berjalan konkuren.
func (st *execState) executeNode(ctx context.Context, node *Node, workflowInput any) (any, bool, error) {
	if node.When != "" {
		condVal, present := st.conditionValue(node.When)
		if !present {
			st.emit(node, TraceSkipped, st.peekStep(), 0)
			return nil, true, nil
		}
		condBool, ok := condVal.(bool)
		if !ok {
			step := st.peekStep()
			st.emit(node, TraceError, step, 0)
			return nil, false, &RunError{NodeID: node.ID, Step: step,
				Err: fmt.Errorf("%w: condition node %q produced non-bool %T", errs.ErrInvalidState, node.When, condVal)}
		}
		if condBool != *node.WhenValue {
			st.emit(node, TraceSkipped, st.peekStep(), 0)
			return nil, true, nil
		}
	}

	iterations := 1
	if node.Repeat != nil {
		iterations = node.Repeat.Count
	}
	inputs := st.snapshotInputs(node)
	var previous any
	var output any
	for iter := 0; iter < iterations; iter++ {
		if err := ctx.Err(); err != nil {
			step := st.peekStep()
			st.emit(node, TraceError, step, iter)
			return nil, false, &RunError{NodeID: node.ID, Step: step, Err: err}
		}
		effectKey := ""
		if node.IdempotencyKey != "" {
			effectKey = fmt.Sprintf("%s|%s|%d", node.IdempotencyKey, node.ID, iter)
			if st.effectCommitted(effectKey) {
				// Efek iterasi ini sudah commit (mis. registry eksternal
				// dipulihkan setelah crash): jangan ulang handler.
				st.emit(node, TraceSkipped, st.peekStep(), iter)
				continue
			}
		}
		// Reservasi atomik step (+ model call) sebelum handler jalan.
		st.mu.Lock()
		if st.run.StepsExecuted == math.MaxInt64 {
			st.mu.Unlock()
			st.emitBudget(node, st.run.StepsExecuted, iter)
			return nil, false, budgetError(node.ID, st.run.StepsExecuted, "step counter overflow")
		}
		step := st.run.StepsExecuted + 1
		if st.budget.MaxSteps > 0 && step > st.budget.MaxSteps {
			st.mu.Unlock()
			st.emitBudget(node, step, iter)
			return nil, false, budgetError(node.ID, step, "step budget %d exceeded", st.budget.MaxSteps)
		}
		if node.Kind == NodeModel && st.budget.MaxModelCalls > 0 && (st.run.ModelCalls == math.MaxInt64 || st.run.ModelCalls+1 > st.budget.MaxModelCalls) {
			st.mu.Unlock()
			st.emitBudget(node, step, iter)
			return nil, false, budgetError(node.ID, step, "model call budget %d exceeded", st.budget.MaxModelCalls)
		}
		st.run.StepsExecuted++
		if node.Kind == NodeModel {
			st.run.ModelCalls++
		}
		st.mu.Unlock()

		st.emit(node, TraceStart, step, iter)
		value, err := invokeNodeHandler(node, ctx, NodeInput{
			WorkflowInput: workflowInput,
			Inputs:        inputs,
			Previous:      previous,
			Iteration:     iter,
		})
		if err != nil {
			st.emit(node, TraceError, step, iter)
			return nil, false, &RunError{NodeID: node.ID, Step: step, Err: err}
		}
		// Accounting token/output pasca-eksekusi.
		st.mu.Lock()
		if node.Kind == NodeModel {
			if mr, ok := value.(ModelResult); ok {
				if mr.Tokens < 0 {
					st.mu.Unlock()
					st.emit(node, TraceError, step, iter)
					return nil, false, &RunError{NodeID: node.ID, Step: step,
						Err: fmt.Errorf("%w: model result tokens must be non-negative", errs.ErrInvalidState)}
				}
				if mr.Tokens > 0 && st.run.TokensUsed > math.MaxInt64-mr.Tokens {
					st.mu.Unlock()
					st.emit(node, TraceError, step, iter)
					return nil, false, &RunError{NodeID: node.ID, Step: step,
						Err: fmt.Errorf("%w: token accounting overflow", errs.ErrInvalidState)}
				}
				st.run.TokensUsed += mr.Tokens
				value = mr.Value
			}
		}
		st.run.OutputBytes += estimateOutputBytes(value)
		outputBytes := st.run.OutputBytes
		tokensUsed := st.run.TokensUsed
		st.mu.Unlock()

		st.emit(node, TraceFinish, step, iter)
		if st.budget.MaxTokens > 0 && tokensUsed > st.budget.MaxTokens {
			st.emitBudget(node, step, iter)
			return nil, false, budgetError(node.ID, step, "token budget %d exceeded (%d used)", st.budget.MaxTokens, tokensUsed)
		}
		if st.budget.MaxOutputBytes > 0 && outputBytes > st.budget.MaxOutputBytes {
			st.emitBudget(node, step, iter)
			return nil, false, budgetError(node.ID, step, "output byte budget %d exceeded (%d used)", st.budget.MaxOutputBytes, outputBytes)
		}
		// Commit efek hanya sesudah semua penolakan pasca-handler
		// (budget token/output) lolos: run yang gagal budget tidak
		// boleh menandai efek ter-commit, karena retry akan
		// melewatkan handler secara diam-diam (regresi D2-4).
		if effectKey != "" {
			st.commitEffect(effectKey, node.ID, iter)
		}
		previous = value
		output = value
	}
	return output, false, nil
}

func isContextError(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}
