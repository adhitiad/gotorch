package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestLoadSafetensorsWeightsPhaseHook(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, dir, entries)
	var phases []SafetensorsLoadPhase
	state, _, err := LoadSafetensorsWeights(context.Background(), dir, index, SafetensorsLoadOptions{
		OnPhaseStart: func(phase SafetensorsLoadPhase) { phases = append(phases, phase) },
	}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights with hook: %v", err)
	}
	defer state.Close()
	want := []SafetensorsLoadPhase{SafetensorsPhaseSelecting, SafetensorsPhaseMapping, SafetensorsPhaseReading}
	if !reflect.DeepEqual(phases, want) {
		t.Fatalf("loader phases = %v, want %v", phases, want)
	}
}

func TestCheckpointLoadMetricsFromDirectory(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	model, report, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), tinyLlamaPlan(t, nil), dir, ModelBuildOptions{CollectLoadMetrics: true})
	if err != nil {
		t.Fatalf("metrics build: %v", err)
	}
	defer model.Close()
	if report.Metrics == nil {
		t.Fatal("report metrics must be present when CollectLoadMetrics is set")
	}
	wantPhases := []CheckpointLoadPhase{
		CheckpointPhaseIndexParse,
		CheckpointPhaseTensorMapping,
		CheckpointPhaseShardReads,
		CheckpointPhaseConversion,
		CheckpointPhaseBinding,
	}
	if len(report.Metrics.Phases) != len(wantPhases) {
		t.Fatalf("metric phases = %+v, want %v", report.Metrics.Phases, wantPhases)
	}
	for i, want := range wantPhases {
		metric := report.Metrics.Phases[i]
		if metric.Phase != want {
			t.Fatalf("metric phase %d = %q, want %q (all: %+v)", i, metric.Phase, want, report.Metrics.Phases)
		}
		if metric.HeapAllocAfter == 0 {
			t.Fatalf("metric phase %s has zero heap sample", want)
		}
		if metric.ResidentAfterBytes < 0 {
			t.Fatalf("metric phase %s has negative resident sample %d", want, metric.ResidentAfterBytes)
		}
	}
}

func TestCheckpointMemoryBudgetAdmission(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
	plan := tinyLlamaPlan(t, nil)
	skeleton, err := checkpointSkeletonBytes(plan, dtype.Float32, false, false)
	if err != nil {
		t.Fatal(err)
	}
	const materialized = 10944 // fixture F32: sumber 5472 + konversi 5472
	total := skeleton + materialized

	newBudget := func(limit int64) *memory.Budget {
		budget, err := memory.NewBudget(memory.BudgetConfig{
			Limits: memory.BudgetLimits{HeapBytes: limit},
			Policy: memory.PressureReject,
		})
		if err != nil {
			t.Fatal(err)
		}
		return budget
	}

	t.Run("one byte short rejects and releases everything", func(t *testing.T) {
		budget := newBudget(total - 1)
		model, _, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{MemoryBudget: budget})
		if model != nil {
			_ = model.Close()
			t.Fatal("over-budget build must not publish a model")
		}
		if !errors.Is(err, memory.ErrMemoryLimit) {
			t.Fatalf("over-budget error = %v, want ErrMemoryLimit", err)
		}
		if resolution == nil {
			t.Fatal("over-budget error after resolution must still return the resolution")
		}
		if usage := budget.Stats().Usage.HeapBytes; usage != 0 {
			t.Fatalf("budget usage after rejected load = %d, want 0 (reservations released)", usage)
		}
	})
	t.Run("exact budget admits and releases after load", func(t *testing.T) {
		budget := newBudget(total)
		model, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{MemoryBudget: budget})
		if err != nil {
			t.Fatalf("exact-budget build: %v", err)
		}
		_ = model.Close()
		if usage := budget.Stats().Usage.HeapBytes; usage != 0 {
			t.Fatalf("budget usage after successful load = %d, want 0 (admission-only reservation)", usage)
		}
	})
	t.Run("direct builder skeleton admission", func(t *testing.T) {
		resolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
		if err != nil {
			t.Fatal(err)
		}
		budget := newBudget(skeleton - 1)
		model, _, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, resolution.Index, ModelBuildOptions{MemoryBudget: budget})
		if model != nil {
			_ = model.Close()
			t.Fatal("skeleton-over-budget build must not publish a model")
		}
		if !errors.Is(err, memory.ErrMemoryLimit) {
			t.Fatalf("skeleton budget error = %v, want ErrMemoryLimit", err)
		}
		if usage := budget.Stats().Usage.HeapBytes; usage != 0 {
			t.Fatalf("budget usage after skeleton rejection = %d, want 0", usage)
		}
	})
}

func TestCheckpointMemoryBudgetQueueCancellation(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{HeapBytes: 10944},
		Policy: memory.PressureQueue,
	})
	if err != nil {
		t.Fatal(err)
	}
	held, err := budget.Reserve(context.Background(), memory.MemoryHeap, 10944)
	if err != nil {
		t.Fatalf("hold budget: %v", err)
	}
	defer func() { _ = held.Release() }()

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	started := time.Now()
	model, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(ctx, tinyLlamaPlan(t, nil), dir, ModelBuildOptions{MemoryBudget: budget})
	if model != nil {
		_ = model.Close()
		t.Fatal("queued-cancelled build must not publish a model")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("queued budget error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed := time.Since(started); elapsed > 5*time.Second {
		t.Fatalf("queued budget cancellation took %v, want prompt ctx-driven return", elapsed)
	}
}

type checkpointCountingContext struct {
	context.Context
	calls int
}

func (c *checkpointCountingContext) Err() error {
	c.calls++
	if c.calls > 35 {
		return context.Canceled
	}
	return nil
}

func (c *checkpointCountingContext) Deadline() (time.Time, bool) { return time.Time{}, false }
func (c *checkpointCountingContext) Done() <-chan struct{}       { return nil }
func (c *checkpointCountingContext) Value(key any) any           { return nil }

func TestCheckpointCancellationDuringConversion(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	ctx := &checkpointCountingContext{Context: context.Background()}
	model, _, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(ctx, tinyLlamaPlan(t, nil), dir, ModelBuildOptions{})
	if model != nil {
		_ = model.Close()
		t.Fatal("cancelled build must not publish a model")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation error = %v, want context.Canceled (calls=%d)", err, ctx.calls)
	}
	if resolution == nil {
		t.Fatal("cancellation after resolution must still return the resolution")
	}
}

func TestCheckpointRepeatedAndConcurrentLoads(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	loadAndRead := func(plan *HuggingFacePlan) ([]float32, error) {
		model, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{})
		if err != nil {
			return nil, err
		}
		defer model.Close()
		value := model.Embedding.Weight.Value()
		defer value.Close()
		values, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		if len(values) < 4 {
			return nil, errors.New("embedding too small")
		}
		return append([]float32(nil), values[:4]...), nil
	}

	reference, err := loadAndRead(tinyLlamaPlan(t, nil))
	if err != nil {
		t.Fatalf("reference load: %v", err)
	}
	for cycle := 0; cycle < 3; cycle++ {
		values, err := loadAndRead(tinyLlamaPlan(t, nil))
		if err != nil {
			t.Fatalf("sequential cycle %d: %v", cycle, err)
		}
		if !reflect.DeepEqual(values, reference) {
			t.Fatalf("sequential cycle %d embedding prefix = %v, want %v", cycle, values, reference)
		}
	}

	plans := make([]*HuggingFacePlan, 4)
	for i := range plans {
		plans[i] = tinyLlamaPlan(t, nil)
	}
	type loadResult struct {
		values []float32
		err    error
	}
	results := make(chan loadResult, len(plans))
	var wg sync.WaitGroup
	for _, plan := range plans {
		wg.Add(1)
		go func(plan *HuggingFacePlan) {
			defer wg.Done()
			values, err := loadAndRead(plan)
			results <- loadResult{values: values, err: err}
		}(plan)
	}
	wg.Wait()
	close(results)
	count := 0
	for result := range results {
		count++
		if result.err != nil {
			t.Fatalf("concurrent load: %v", result.err)
		}
		if !reflect.DeepEqual(result.values, reference) {
			t.Fatalf("concurrent embedding prefix = %v, want %v", result.values, reference)
		}
	}
	if count != len(plans) {
		t.Fatalf("concurrent results = %d, want %d", count, len(plans))
	}
}

// TestCheckpointBoundedWithoutBudget membuktikan R4 (T49.11): jalur tanpa
// MemoryBudget tetap TERBATAS oleh batas materialisasi eksplisit
// (MaxMaterializedBytes) atau limit loader - bukan tak terbatas. Penolakan
// terjadi sebelum model diterbitkan.
func TestCheckpointBoundedWithoutBudget(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	model, _, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), tinyLlamaPlan(t, nil), dir, ModelBuildOptions{MaxMaterializedBytes: 1})
	if model != nil {
		_ = model.Close()
		t.Fatal("materialization-over-limit build must not publish a model")
	}
	var limitErr *ResourceLimitError
	if !errors.As(err, &limitErr) || limitErr.Limit != "checkpoint_materialized_bytes" {
		t.Fatalf("error = %v, want ResourceLimitError checkpoint_materialized_bytes", err)
	}
	if resolution == nil {
		t.Fatal("limit rejection after resolution must still return the resolution")
	}
}

// TestCheckpointLoadReleasesStorageHandles menutup transisi publish non-GGUF:
// pada sukses maupun gagal, handle storage (file shard) tidak tertinggal.
// Baseline storage dikembalikan tepat setelah Close atau setelah error.
func TestCheckpointLoadReleasesStorageHandles(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	baseline := storage.Stats()
	model, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), tinyLlamaPlan(t, nil), dir, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Fatalf("model.Close: %v", err)
	}
	if after := storage.Stats(); after != baseline {
		t.Fatalf("storage leak after successful load+close: after=%+v baseline=%+v", after, baseline)
	}

	// Jalur gagal: header shard dirusak sehingga load error tanpa publish.
	path := filepath.Join(dir, ModelBundleWeightsFile)
	if err := os.Truncate(path, 8); err != nil {
		t.Fatal(err)
	}
	model, _, _, err = BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), tinyLlamaPlan(t, nil), dir, ModelBuildOptions{})
	if err == nil {
		_ = model.Close()
		t.Fatal("corrupt shard must fail")
	}
	if model != nil {
		_ = model.Close()
		t.Fatal("failed load must not publish a model")
	}
	if after := storage.Stats(); after != baseline {
		t.Fatalf("storage leak after failed load: after=%+v baseline=%+v", after, baseline)
	}
}

func TestCheckpointResolutionErrorSanitizationAndTraversal(t *testing.T) {
	dir := t.TempDir()

	t.Run("missing directory path not in error", func(t *testing.T) {
		missing := filepath.Join(dir, "missing-subdir")
		_, err := ResolveCheckpointIndex(missing, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
		if err == nil {
			t.Fatal("missing directory must fail")
		}
		if strings.Contains(err.Error(), missing) {
			t.Fatalf("missing directory error leaks local path: %v", err)
		}
	})
	t.Run("traversal shard name rejected", func(t *testing.T) {
		writeCheckpointIndexFile(t, dir, map[string]string{"w": "../outside.safetensors"})
		_, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("traversal shard error = %v, want ErrInvalidArgument", err)
		}
		if strings.Contains(err.Error(), dir) {
			t.Fatalf("traversal error leaks local path: %v", err)
		}
	})
	t.Run("missing shard path not in error", func(t *testing.T) {
		missingDir := t.TempDir()
		writeCheckpointIndexFile(t, missingDir, map[string]string{"w": "missing.safetensors"})
		_, err := ResolveCheckpointIndex(missingDir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
		if err == nil {
			t.Fatal("missing shard must fail resolution")
		}
		if strings.Contains(err.Error(), missingDir) {
			t.Fatalf("missing shard error leaks local path: %v", err)
		}
	})
}
