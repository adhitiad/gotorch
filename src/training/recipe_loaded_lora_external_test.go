package training_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

// Kualifikasi e2e T35.5 tier CI: checkpoint SafeTensors tiny tied
// dimuat lewat jalur TASK_32 yang sama dengan tier SmolLM2, LoRA
// diinjeksi pada query+value, dilatih lewat varian recipe LoRA
// (TASK_34 path), lalu adapter disimpan sebagai file berversi dan
// sebagai bagian checkpoint v4, dan keduanya direproduksi pada
// model segar.

func t35TinyPlan(t *testing.T) *interop.HuggingFacePlan {
	t.Helper()
	arch, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	return &interop.HuggingFacePlan{
		Architecture:          arch,
		DType:                 dtype.Float32,
		VocabularySize:        260,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                2,
		MaxPositionEmbeddings: 128,
		RoPETheta:             10000,
		BOS:                   []int64{256},
		EOS:                   []int64{257},
		PAD:                   []int64{257},
		TieWordEmbeddings:     true,
		HasTieWordEmbeddings:  true,
	}
}

func t35WriteTinyCheckpoint(t *testing.T) (string, *data.HuggingFaceByteLevelTokenizer) {
	t.Helper()
	tokenizer := t34ExternalTokenizer(t)
	dir := t.TempDir()
	entries := t34ExternalEntries(t)
	defer func() {
		for _, e := range entries {
			_ = e.Tensor.Close()
		}
	}()
	if err := interop.WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, interop.DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	return dir, tokenizer
}

func t35LoadTiny(t *testing.T, ctx context.Context, dir string, tokenizer *data.HuggingFaceByteLevelTokenizer) *interop.LoadedCheckpointModel {
	t.Helper()
	loaded, err := interop.LoadExecutableHuggingFaceCheckpoint(ctx, t35TinyPlan(t), dir, tokenizer, "t35-tiny-rev", interop.ModelBuildOptions{})
	if err != nil {
		t.Fatalf("LoadExecutableHuggingFaceCheckpoint: %v", err)
	}
	t.Cleanup(func() { _ = loaded.Model.Close() })
	return loaded
}

func t35Inject(t *testing.T, loaded *interop.LoadedCheckpointModel) *peft.Adapter {
	t.Helper()
	adapter, err := peft.NewAdapter("t35adapter")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = adapter.Close() })
	report, err := peft.InjectLoRAIntoDecoderOnly(loaded.Model, adapter, peft.InjectLoRAOptions{
		Targets: []string{"layers.*.attention.query", "layers.*.attention.value"},
		Rank:    2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	})
	if err != nil {
		t.Fatalf("InjectLoRA: %v", err)
	}
	if len(report.Injected) != 4 {
		t.Fatalf("injected = %v, want 4", report.Injected)
	}
	return adapter
}

func t35LabeledLoader(t *testing.T, ctx context.Context, tokenizer data.Tokenizer) *data.DataLoader {
	t.Helper()
	jsonl := "{\"instruction\":\"Say the number one.\",\"input\":\"\",\"output\":\"One.\"}\n" +
		"{\"instruction\":\"Add one and one.\",\"input\":\"\",\"output\":\"Two.\"}\n"
	dataset, err := data.NewSourceDataset(ctx, data.NewJSONLSourceFromReader(strings.NewReader(jsonl)), 10)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dataset.Close() })
	tmpl, ok := data.LookupChatTemplate("chatml/1")
	if !ok {
		t.Fatal("chatml/1 tidak ditemukan")
	}
	collate, err := data.NewInstructionCollateWithConfig(tokenizer, data.InstructionCollateConfig{
		MaxLen: 128, Truncate: data.TruncateNone, Template: tmpl,
		TokenizerRevision: "synthetic-t34/1", StartToken: "<|im_start|>",
		EOSToken: "<|im_end|>", PadToken: "<|endoftext|>",
	})
	if err != nil {
		t.Fatal(err)
	}
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, collate.Collate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	return loader
}

func t35SnapshotModel(t *testing.T, loaded *interop.LoadedCheckpointModel) map[string][]float32 {
	t.Helper()
	out := make(map[string][]float32)
	for _, named := range loaded.Model.Parameters() {
		values, err := tensor.Read[float32](named.Parameter.Value())
		if err != nil {
			t.Fatal(err)
		}
		out[named.Name] = append([]float32(nil), values...)
	}
	return out
}

func t35Recipe(t *testing.T, loaded *interop.LoadedCheckpointModel, adapter *peft.Adapter, loader *data.DataLoader, epochs int) *training.LoadedModelRecipe {
	t.Helper()
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	cfg := training.DefaultRecipeConfig()
	cfg.Epochs = epochs
	cfg.Seed = 7
	cfg.LearningRate = 0.2
	cfg.Optimizer = "adam"
	cfg.Scheduler = "constant"
	recipe, err := training.NewLoadedModelRecipeWithAdapter(cfg, loaded.Model, adapter, loaded.Tokenizer, loader, sampler, training.LoadedModelIdentity{
		SourceRevision:    loaded.Summary.SourceRevision,
		TokenizerRevision: "synthetic-t34/1",
		TemplateVersion:   "chatml/1",
	}, nil)
	if err != nil {
		t.Fatalf("NewLoadedModelRecipeWithAdapter: %v", err)
	}
	t.Cleanup(func() { _ = recipe.Close() })
	return recipe
}

func TestT35LoRALoadedCheckpointTrainsEndToEnd(t *testing.T) {
	ctx := context.Background()
	dir, tokenizer := t35WriteTinyCheckpoint(t)

	loaded := t35LoadTiny(t, ctx, dir, tokenizer)
	if !loaded.Report.TiedWeights {
		t.Fatalf("fixture harus tied: %+v", loaded.Report)
	}
	adapter := t35Inject(t, loaded)
	loader := t35LabeledLoader(t, ctx, loaded.Tokenizer)

	modelBefore := t35SnapshotModel(t, loaded)
	trainable, err := peft.TrainableParameters(adapter)
	if err != nil {
		t.Fatal(err)
	}
	trainableElems := int64(0)
	for _, named := range trainable {
		metadata, err := named.Parameter.Value().Metadata()
		if err != nil {
			t.Fatal(err)
		}
		count := int64(1)
		for _, dim := range metadata.Shape().Dims() {
			count *= dim
		}
		trainableElems += count
	}
	bBefore, err := tensor.Read[float32](adapter.Wrappers()[0].B.Value())
	if err != nil {
		t.Fatal(err)
	}

	recipe := t35Recipe(t, loaded, adapter, loader, 100)
	var memBefore, memAfter runtime.MemStats
	runtime.ReadMemStats(&memBefore)
	start := time.Now()
	result, err := recipe.Train(ctx)
	stepElapsed := time.Since(start)
	runtime.ReadMemStats(&memAfter)
	if err != nil {
		t.Fatalf("Train LoRA: %v (%+v)", err, result)
	}
	bAfter, err := tensor.Read[float32](adapter.Wrappers()[0].B.Value())
	if err != nil {
		t.Fatal(err)
	}
	bChanged := false
	maxAbsB := float32(0)
	for i := range bBefore {
		if bBefore[i] != bAfter[i] {
			bChanged = true
		}
		if v := bAfter[i]; v < 0 {
			if -v > maxAbsB {
				maxAbsB = -v
			}
		} else if v > maxAbsB {
			maxAbsB = v
		}
	}
	if !bChanged {
		t.Fatal("B adapter tidak berubah setelah training")
	}
	modelAfter := t35SnapshotModel(t, loaded)
	for name, before := range modelBefore {
		after := modelAfter[name]
		if len(after) != len(before) {
			t.Fatalf("parameter %s berubah jumlah", name)
		}
		for i := range before {
			if before[i] != after[i] {
				t.Fatalf("parameter base %s berubah pada training LoRA [%d]", name, i)
			}
		}
	}
	firstLoss := result.EpochResults[0].Loss
	finalLoss := result.EpochResults[len(result.EpochResults)-1].Loss
	for i, epoch := range result.EpochResults {
		if math.IsNaN(epoch.Loss) || math.IsInf(epoch.Loss, 0) {
			t.Fatalf("epoch %d loss non-finite %g", i, epoch.Loss)
		}
	}
	t.Logf("loss first=%g final=%g trainableParams=%d elems=%d maxAbsB=%g stepElapsed=%s allocDelta=%d",
		firstLoss, finalLoss, len(trainable), trainableElems, maxAbsB, stepElapsed,
		int64(memAfter.TotalAlloc)-int64(memBefore.TotalAlloc))
	if !(finalLoss < firstLoss) {
		t.Fatalf("loss LoRA tidak menurun pada fixture overfit: first=%g final=%g", firstLoss, finalLoss)
	}
	evalTrained, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}

	identity := peft.AdapterFileIdentity{
		BaseModelID: "synthetic-t35-tiny", BaseModelRevision: "t35-tiny-rev", Architecture: "llama",
	}
	adapterPath := filepath.Join(t.TempDir(), "adapter.gtadapter")
	if err := peft.SaveAdapterFile(adapterPath, adapter, identity); err != nil {
		t.Fatalf("SaveAdapterFile: %v", err)
	}
	stat, err := os.Stat(adapterPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("evalTrained=%g adapterFileBytes=%d", evalTrained.Loss, stat.Size())

	checkpointPath := filepath.Join(t.TempDir(), "lora-checkpoint.bin")
	if err := recipe.Checkpoint(checkpointPath); err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}

	// Model segar + injeksi ulang + load file adapter: reproduksi.
	loaded2 := t35LoadTiny(t, ctx, dir, tokenizer)
	adapter2 := t35Inject(t, loaded2)
	loader2 := t35LabeledLoader(t, ctx, loaded2.Tokenizer)
	if _, err := peft.LoadAdapterFile(adapterPath, adapter2, identity); err != nil {
		t.Fatalf("LoadAdapterFile: %v", err)
	}
	recipe2 := t35Recipe(t, loaded2, adapter2, loader2, 1)
	evalLoaded, err := recipe2.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate setelah load adapter: %v", err)
	}
	if diff := math.Abs(evalLoaded.Loss - evalTrained.Loss); diff > 1e-6 {
		t.Fatalf("eval setelah load adapter divergen: %g vs %g (diff %g)", evalLoaded.Loss, evalTrained.Loss, diff)
	}

	// Checkpoint v4: ganggu B adapter2, Restore harus memulihkannya.
	if err := adapter2.Wrappers()[0].B.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] += 0.1
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := recipe2.Restore(checkpointPath); err != nil {
		t.Fatalf("Restore checkpoint v4: %v", err)
	}
	evalRestored, err := recipe2.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate setelah restore: %v", err)
	}
	if diff := math.Abs(evalRestored.Loss - evalTrained.Loss); diff > 1e-6 {
		t.Fatalf("eval setelah restore divergen: %g vs %g (diff %g)", evalRestored.Loss, evalTrained.Loss, diff)
	}
}
