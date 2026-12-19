package compiler

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// eventSentinel adalah nilai output placeholder untuk executor sintetis yang
// tidak menghasilkan tensor nyata (hanya untuk tes/benchmark penjadwalan;
// closeProducedTensors melewati nilai non-tensor).
var eventSentinel = new(struct{})

type sentinelExec struct{}

func (sentinelExec) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	for _, outID := range step.Outputs {
		outputs[outID] = eventSentinel
	}
	return nil
}

type recordingExec struct {
	mu    sync.Mutex
	order []NodeID
}

func (r *recordingExec) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	r.mu.Lock()
	r.order = append(r.order, step.ID)
	r.mu.Unlock()
	for _, outID := range step.Outputs {
		outputs[outID] = eventSentinel
	}
	return nil
}

type countingExec struct{ calls *atomic.Int64 }

func (c *countingExec) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	c.calls.Add(1)
	for _, outID := range step.Outputs {
		outputs[outID] = eventSentinel
	}
	return nil
}

// boundExec mencatat konkurensi maksimum yang teramati dan melakukan busy work
// agar tumpang tindih worker dapat diamati secara deterministik.
type boundExec struct {
	cur, max atomic.Int32
	iters    int
}

func (b *boundExec) Execute(_ context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	n := b.cur.Add(1)
	for {
		old := b.max.Load()
		if n <= old || b.max.CompareAndSwap(old, n) {
			break
		}
	}
	acc := 0.0
	for i := 0; i < b.iters; i++ {
		acc += float64(i)*0.5 + 0.25
	}
	if acc == math.Inf(-1) {
		outputs[ValueID(-1)] = acc // cegah dead-code elimination
	}
	b.cur.Add(-1)
	for _, outID := range step.Outputs {
		outputs[outID] = eventSentinel
	}
	return nil
}

// TestEventDrivenPreCancelledContext membuktikan context yang sudah dibatalkan
// sebelum run gagal segera tanpa memanggil executor sama sekali.
func TestEventDrivenPreCancelledContext(t *testing.T) {
	plan := &ExecutionPlan{
		steps: []ExecutionStep{
			{ID: 1, Op: OpAdd, Outputs: []ValueID{101}},
			{ID: 2, Op: OpAdd, Outputs: []ValueID{102}},
		},
		maxWorkers: 2,
	}
	var calls atomic.Int64
	engine := NewExecutionEngine(plan, &countingExec{calls: &calls})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := engine.RunParallelEventDriven(ctx, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if calls.Load() != 0 {
		t.Fatalf("executor dipanggil %d kali, want 0", calls.Load())
	}
}

// TestEventDrivenCycleDetection membuktikan siklus pada plan hand-crafted
// mengembalikan ErrInvalidGraph tanpa memanggil executor, sama seperti wave.
func TestEventDrivenCycleDetection(t *testing.T) {
	plan := &ExecutionPlan{
		steps: []ExecutionStep{
			{ID: 1, Op: OpAdd, Outputs: []ValueID{101}, Dependencies: []NodeID{2}},
			{ID: 2, Op: OpAdd, Outputs: []ValueID{102}, Dependencies: []NodeID{1}},
		},
		maxWorkers: 2,
	}
	var calls atomic.Int64
	engine := NewExecutionEngine(plan, &countingExec{calls: &calls})
	err := engine.RunParallelEventDriven(context.Background(), nil)
	if !errors.Is(err, errs.ErrInvalidGraph) || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("event err = %v, want ErrInvalidGraph cycle", err)
	}
	waveErr := engine.RunParallel(context.Background(), nil)
	if !errors.Is(waveErr, errs.ErrInvalidGraph) || !strings.Contains(waveErr.Error(), "cycle") {
		t.Fatalf("wave err = %v, want ErrInvalidGraph cycle", waveErr)
	}
	if calls.Load() != 0 {
		t.Fatalf("executor dipanggil %d kali, want 0", calls.Load())
	}
}

// TestEventDrivenSideEffectOrdering membuktikan step side-effect dieksekusi
// dalam urutan plan meski worker > 1 (rantai edge side-effect), pada mode
// event maupun wave.
func TestEventDrivenSideEffectOrdering(t *testing.T) {
	buildPlan := func() *ExecutionPlan {
		return &ExecutionPlan{
			steps: []ExecutionStep{
				{ID: 1, Op: OpAdd, Outputs: []ValueID{101}, SideEffects: true},
				{ID: 2, Op: OpAdd, Outputs: []ValueID{102}, SideEffects: true},
				{ID: 3, Op: OpAdd, Outputs: []ValueID{103}, SideEffects: true},
				{ID: 4, Op: OpAdd, Outputs: []ValueID{104}, SideEffects: true},
				{ID: 5, Op: OpAdd, Outputs: []ValueID{105}, Inputs: []ValueID{101}, Dependencies: []NodeID{1}},
			},
			maxWorkers: 4,
		}
	}
	run := func(t *testing.T, mode string) {
		t.Helper()
		rec := &recordingExec{}
		engine := NewExecutionEngine(buildPlan(), rec)
		var runErr error
		if mode == "event" {
			runErr = engine.RunParallelEventDriven(context.Background(), nil)
		} else {
			runErr = engine.RunParallel(context.Background(), nil)
		}
		if runErr != nil {
			t.Fatalf("%s: run: %v", mode, runErr)
		}
		if len(rec.order) != 5 {
			t.Fatalf("%s: executed %d steps, want 5", mode, len(rec.order))
		}
		pos := make(map[NodeID]int, len(rec.order))
		for i, id := range rec.order {
			pos[id] = i
		}
		for _, pair := range [][2]NodeID{{1, 2}, {2, 3}, {3, 4}} {
			if pos[pair[0]] >= pos[pair[1]] {
				t.Fatalf("%s: side-effect order %d sebelum %d dilanggar: %v", mode, pair[0], pair[1], rec.order)
			}
		}
	}
	t.Run("event", func(t *testing.T) { run(t, "event") })
	t.Run("wave", func(t *testing.T) { run(t, "wave") })
}

// TestEventDrivenWorkerBound membuktikan konkurensi executor tidak pernah
// melampaui MaxWorkers dan paralelisme nyata terjadi pada plan lebar.
func TestEventDrivenWorkerBound(t *testing.T) {
	const stepCount = 16
	stepsList := make([]ExecutionStep, 0, stepCount)
	for i := 1; i <= stepCount; i++ {
		stepsList = append(stepsList, ExecutionStep{ID: NodeID(i), Op: OpAdd, Outputs: []ValueID{ValueID(100 + i)}})
	}
	plan := &ExecutionPlan{steps: stepsList, maxWorkers: 2}
	exec := &boundExec{iters: 500_000}
	engine := NewExecutionEngine(plan, exec)
	if err := engine.RunParallelEventDriven(context.Background(), nil); err != nil {
		t.Fatalf("run: %v", err)
	}
	if got := exec.max.Load(); got > 2 {
		t.Fatalf("konkurensi maksimum %d melampaui MaxWorkers=2", got)
	}
	if got := exec.max.Load(); got < 2 {
		t.Fatalf("konkurensi maksimum %d, want >= 2 (paralelisme tidak teramati)", got)
	}
}

// TestEventDrivenResultsChannelEmitsAllSteps membuktikan channel hasil
// streaming menerima tepat satu ExecutionResult per step pada jalur sukses.
func TestEventDrivenResultsChannelEmitsAllSteps(t *testing.T) {
	plan := &ExecutionPlan{
		steps: []ExecutionStep{
			{ID: 1, Op: OpAdd, Outputs: []ValueID{101}},
			{ID: 2, Op: OpAdd, Outputs: []ValueID{102}},
			{ID: 3, Op: OpAdd, Outputs: []ValueID{103}},
		},
		maxWorkers: 2,
	}
	engine := NewExecutionEngine(plan, sentinelExec{})
	results := make(chan ExecutionResult, 8)
	if err := engine.RunParallelEventDriven(context.Background(), results); err != nil {
		t.Fatalf("run: %v", err)
	}
	seen := make(map[NodeID][]ValueID, 3)
	for i := 0; i < 3; i++ {
		r := <-results
		if r.Err != nil {
			t.Fatalf("result %d: err = %v", i, r.Err)
		}
		seen[r.StepID] = r.Outputs
	}
	if len(seen) != 3 {
		t.Fatalf("step unik = %d, want 3", len(seen))
	}
	for _, s := range plan.Steps() {
		outs, ok := seen[s.ID]
		if !ok {
			t.Fatalf("step %d tidak terkirim", s.ID)
		}
		if len(outs) != len(s.Outputs) {
			t.Fatalf("step %d: outputs = %v, want %v", s.ID, outs, s.Outputs)
		}
	}
}
