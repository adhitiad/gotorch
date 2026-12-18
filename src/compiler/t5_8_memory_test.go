package compiler

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMemoryPlanSlotCompatibilityFields(t *testing.T) {
	g, _, _ := buildT55MatMulGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	var mmOut ValueID
	for _, n := range g.Nodes() {
		if n.Op == OpMatMul {
			mmOut = n.Outputs[0].ID
		}
	}
	vp, ok := mp.values[mmOut]
	if !ok {
		t.Fatal("matmul output missing from memory plan")
	}
	if vp.DType != dtype.Float32 || vp.Layout != tensor.LayoutContiguous {
		t.Fatalf("slot dtype/layout = %v/%v, want float32/contiguous", vp.DType, vp.Layout)
	}
	if vp.Alignment != 4 {
		t.Fatalf("alignment = %d, want 4", vp.Alignment)
	}
	if vp.Device.ID != "cpu:0" {
		t.Fatalf("device = %v, want cpu:0", vp.Device)
	}
	if vp.WorkspaceBytes != 1024 {
		t.Fatalf("workspace = %d, want 1024 (32 rows x 4 cols x 8 bytes)", vp.WorkspaceBytes)
	}
}

func TestMemoryPlanReuseRequiresTransitiveDependency(t *testing.T) {
	g := NewGraph("t58-transitive")
	x, _ := g.AddValue(dtype.Float32, []int64{2})
	y, _ := g.AddValue(dtype.Float32, []int64{2})
	r1, _ := g.AddNode(OpRelu, x)
	r2, _ := g.AddNode(OpRelu, r1.Outputs[0])
	r3, _ := g.AddNode(OpRelu, y)
	r4, _ := g.AddNode(OpRelu, r3.Outputs[0])
	if _, err := g.AddNode(OpOutput, r2.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	_ = r4
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	// r1.out live range ends at step 1 and r3.out starts at step 2
	// (index-disjoint), but r3's producer does not transitively depend on
	// r1's last consumer, so parallel scheduling could run r3 first:
	// reuse must be denied.
	if mp.AllocatorID(r1.Outputs[0].ID) == mp.AllocatorID(r3.Outputs[0].ID) {
		t.Fatal("index-disjoint but unordered values must not share a slot")
	}
}

func TestMemoryPlanBudgetRejectsOverPeak(t *testing.T) {
	g, _, _ := buildT55MatMulGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	peak := mp.PeakBytes()
	if peak <= 0 {
		t.Fatalf("peak = %d, want positive", peak)
	}
	if _, err := NewMemoryPlanWithBudget(g, plan, peak-1); err == nil {
		t.Fatal("budget below peak should fail planning explicitly")
	}
	fitted, err := NewMemoryPlanWithBudget(g, plan, peak)
	if err != nil {
		t.Fatalf("budget equal to peak should fit: %v", err)
	}
	if fitted.BudgetBytes() != peak {
		t.Fatalf("budget = %d, want %d", fitted.BudgetBytes(), peak)
	}
	if _, err := NewMemoryPlanWithBudget(g, plan, -1); err == nil {
		t.Fatal("negative budget should be rejected")
	}
}

func TestMemoryPlanReleaseAfter(t *testing.T) {
	_, mp, n1, n2, _, _ := buildReuseGraph(t)
	release, ok := mp.ReleaseAfter(n2.Outputs[0].ID)
	if !ok {
		t.Fatal("ReleaseAfter missing for produced value")
	}
	// n2.out is last consumed by the n3 step in the chain graph.
	steps := mp.steps
	found := false
	for _, step := range steps {
		if step.ID == release {
			found = true
		}
	}
	if !found {
		t.Fatalf("release step %d not in plan steps", release)
	}
	// Release step must be the last consumer of the value.
	vp := mp.values[n2.Outputs[0].ID]
	lastConsumer := vp.Consumers[len(vp.Consumers)-1]
	if release != lastConsumer {
		t.Fatalf("release = %d, want last consumer %d", release, lastConsumer)
	}
	_ = n1
	if _, ok := mp.ReleaseAfter(ValueID(99999)); ok {
		t.Fatal("unknown value must not report a release step")
	}
}

func TestMemoryPlanPeakVsRuntimeTelemetry(t *testing.T) {
	const n = 256
	g := NewGraph("t58-telemetry")
	a, _ := g.AddValue(dtype.Float32, []int64{n, n})
	b, _ := g.AddValue(dtype.Float32, []int64{n, n})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatalf("NewMemoryPlan: %v", err)
	}
	peak := mp.PeakBytes()
	if peak <= 0 {
		t.Fatalf("peak = %d, want positive", peak)
	}

	zeros := make([]float32, n*n)
	ta, err := tensor.From[float32](zeros, n, n)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32](zeros, n, n)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()

	runtime.GC()
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{a.ID: ta, b.ID: tb})
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	delta := int64(after.HeapAlloc) - int64(before.HeapAlloc)
	for _, out := range outs {
		_ = out.Close()
	}
	if delta <= 0 {
		t.Fatalf("runtime heap delta = %d, want positive observed allocation", delta)
	}
	limit := peak*4 + (4 << 20)
	if delta > limit {
		t.Fatalf("runtime heap delta %d exceeds sanity bound %d (peak estimate %d)", delta, limit, peak)
	}
}

func TestConcurrentExecutionsSharePlanSafely(t *testing.T) {
	g, _, _, _, aID, bID := buildT57BranchGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	var outValueID ValueID
	for _, step := range plan.Steps() {
		if step.Op == OpOutput {
			outValueID = step.Outputs[0]
		}
	}
	if outValueID == 0 {
		t.Fatal("output step missing from plan")
	}

	runOnce := func() (*tensor.Tensor, error) {
		ta, err := tensor.From[float32]([]float32{1, 2}, 2)
		if err != nil {
			return nil, err
		}
		defer ta.Close()
		tb, err := tensor.From[float32]([]float32{3, 4}, 2)
		if err != nil {
			return nil, err
		}
		defer tb.Close()
		engine := NewExecutionEngine(plan, exec)
		engine.SetInputValue(aID, ta)
		engine.SetInputValue(bID, tb)
		if err := engine.RunParallel(context.Background(), nil); err != nil {
			return nil, err
		}
		outs := engine.Outputs()
		if tt, ok := outs[outValueID].(*tensor.Tensor); ok {
			return tt, nil
		}
		return nil, errors.New("no tensor output")
	}

	var wg sync.WaitGroup
	results := make([]*tensor.Tensor, 2)
	errs := make([]error, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			results[slot], errs[slot] = runOnce()
		}(i)
	}
	wg.Wait()
	want, err := tensor.From[float32]([]float32{7, 14}, 2)
	if err != nil {
		t.Fatalf("tensor want: %v", err)
	}
	defer want.Close()
	for i := range results {
		if errs[i] != nil {
			t.Fatalf("concurrent run %d: %v", i, errs[i])
		}
		assertTensorClose(t, results[i], want, 1e-5)
		_ = results[i].Close()
	}
}

func TestCachedPlanUsableAfterCacheEviction(t *testing.T) {
	g := NewGraph("t58-cache-evict")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	cache := NewUnboundedCompileCache()
	key := CompileCacheKey{GraphID: plan.GraphID(), IRVersion: IRVersion, NodeCount: g.Len(), ValueCount: g.ValueLen()}
	if !cache.Put(key, plan) {
		t.Fatal("cache Put failed")
	}
	obtained := cache.Get(key)
	if obtained != plan {
		t.Fatal("cache Get did not return the stored plan")
	}
	cache.Clear()
	if cache.Get(key) != nil {
		t.Fatal("cleared cache should miss")
	}
	// The obtained plan reference remains fully usable after eviction.
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(obtained, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	ta, err := tensor.From[float32]([]float32{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32]([]float32{3, 4}, 2)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()
	engine := NewExecutionEngine(obtained, exec)
	engine.SetInputValue(a.ID, ta)
	engine.SetInputValue(b.ID, tb)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("run after eviction: %v", err)
	}
}

func TestParallelCancellationLeavesNoOutputs(t *testing.T) {
	g, _, _, _, aID, bID := buildT57BranchGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	engine := NewExecutionEngine(plan, cancelOnExecuteExecutor{cancel: cancel})
	engine.SetInputValue(aID, struct{}{})
	engine.SetInputValue(bID, struct{}{})
	err = engine.RunParallel(ctx, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("RunParallel error = %v, want context.Canceled", err)
	}
	if len(engine.Outputs()) != 0 {
		t.Fatalf("cancelled run exposed outputs: %v", engine.Outputs())
	}
}
