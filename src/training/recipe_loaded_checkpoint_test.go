package training

import (
	"context"
	"errors"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/transformer"
)

func t34CheckpointLoader(t *testing.T, samplerSeed int64, batchSize int) (*data.DataLoader, *data.RandomSampler) {
	t.Helper()
	ignore := data.LabelIgnoreIndex
	raw := []map[string]any{
		{
			"input_ids":      []int64{256, 97, 98, 257, 258, 258},
			"labels":         []int64{ignore, ignore, 98, 257, ignore, ignore},
			"loss_mask":      []bool{false, false, true, true, false, false},
			"attention_mask": []int64{1, 1, 1, 1, 0, 0},
			"prompt_len":     int64(2),
		},
		{
			"input_ids":      []int64{256, 99, 100, 101, 257, 258},
			"labels":         []int64{ignore, ignore, ignore, 101, 257, ignore},
			"loss_mask":      []bool{false, false, false, true, true, false},
			"attention_mask": []int64{1, 1, 1, 1, 1, 0},
			"prompt_len":     int64(3),
		},
	}
	samples := make([]data.Sample, 0, len(raw))
	for _, fields := range raw {
		sample, err := data.NewSample(fields)
		if err != nil {
			t.Fatal(err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	t.Cleanup(func() { _ = dataset.Close() })
	sampler, err := data.NewRandomSampler(int64(len(samples)), samplerSeed)
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(int64(batchSize), data.KeepLast, data.DefaultCollate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	return loader, sampler
}

func t34CheckpointRecipe(t *testing.T, epochs int, modelSeed int64, samplerSeed int64, batchSize int, identity LoadedModelIdentity) (*LoadedModelRecipe, *transformer.DecoderOnlyModel) {
	t.Helper()
	model := t34LoadedModel(t, func(cfg *transformer.ModelConfig) {
		cfg.RNG = rand.New(rand.NewSource(modelSeed))
	})
	loader, sampler := t34CheckpointLoader(t, samplerSeed, batchSize)
	cfg := t34LoadedRecipeConfig()
	cfg.Epochs = epochs
	cfg.Seed = modelSeed
	cfg.Scheduler = "exponential"
	cfg.Gamma = 0.9
	recipe, err := NewLoadedModelRecipe(cfg, model, t34StubTokenizer{vocab: 259}, loader, sampler, identity, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = recipe.Close() })
	return recipe, model
}

func TestT34LoadedCheckpointResumeEquivalence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "loaded.bin")
	identity := t34Identity()

	reference, refModel := t34CheckpointRecipe(t, 4, 7, 7, 2, identity)
	refResult, err := reference.Train(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	refLosses := epochLosses(refResult)
	refParams := t34SnapshotAll(t, refModel)

	part, partModel := t34CheckpointRecipe(t, 2, 7, 7, 2, identity)
	if _, err := part.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	partLR := part.opt.LearningRate()
	partGen := part.gen.State()
	if err := part.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}
	_ = partModel

	resumed, resumedModel := t34CheckpointRecipe(t, 2, 1234, 99, 2, identity)
	resumed.cfg.LearningRate = 0.5 // LR keliru harus ditimpa checkpoint
	if err := resumed.opt.SetLearningRate(0.5); err != nil {
		t.Fatal(err)
	}
	if err := resumed.Restore(path); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if diff := resumed.opt.LearningRate() - partLR; diff > 1e-15 || diff < -1e-15 {
		t.Fatalf("LR setelah restore=%g want %g", resumed.opt.LearningRate(), partLR)
	}
	if got := resumed.gen.State(); got.Seed != partGen.Seed || got.DrawCount != partGen.DrawCount {
		t.Fatalf("RNG state tidak sama: got %+v want %+v", got, partGen)
	}
	resumedResult, err := resumed.Train(context.Background())
	if err != nil {
		t.Fatalf("Train resumed: %v", err)
	}
	resumedLosses := epochLosses(resumedResult)
	for i, loss := range resumedLosses {
		want := refLosses[2+i]
		diff := loss - want
		if diff < 0 {
			diff = -diff
		}
		t.Logf("epoch %d resumed loss=%g ref=%g diff=%g", 3+i, loss, want, diff)
		if diff > 1e-6 {
			t.Fatalf("loss epoch %d divergen: %g vs %g", 3+i, loss, want)
		}
	}
	paramDiff := t34MaxParamDiff(t34SnapshotAll(t, resumedModel), refParams)
	t.Logf("resume equivalence param maxdiff=%g", paramDiff)
	if paramDiff > 1e-5 {
		t.Fatalf("param setelah resume divergen: diff=%g", paramDiff)
	}
}

func TestT34LoadedRestoreIdentityMismatchLeavesState(t *testing.T) {
	path := filepath.Join(t.TempDir(), "loaded.bin")
	identity := t34Identity()
	source, _ := t34CheckpointRecipe(t, 1, 7, 7, 2, identity)
	if _, err := source.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := source.Checkpoint(path); err != nil {
		t.Fatal(err)
	}

	mismatchedIdentity := identity
	mismatchedIdentity.TokenizerRevision = "stub-lain/9"
	target, targetModel := t34CheckpointRecipe(t, 1, 42, 42, 2, mismatchedIdentity)
	beforeParams := t34SnapshotAll(t, targetModel)
	beforeLR := target.opt.LearningRate()
	beforeOptState, err := target.opt.MarshalState(optim.Parameters(targetModel))
	if err != nil {
		t.Fatal(err)
	}
	beforeSamplerState, err := target.sampler.MarshalState()
	if err != nil {
		t.Fatal(err)
	}
	beforeSchedState, err := target.sched.(optim.StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatal(err)
	}
	if err := target.Restore(path); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("identity mismatch err=%v, want ErrInvalidArgument", err)
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, targetModel), beforeParams); diff != 0 {
		t.Fatalf("param berubah oleh restore yang ditolak: diff=%g", diff)
	}
	if target.opt.LearningRate() != beforeLR {
		t.Fatal("LR berubah oleh restore yang ditolak")
	}
	afterOptState, _ := target.opt.MarshalState(optim.Parameters(targetModel))
	if string(afterOptState) != string(beforeOptState) {
		t.Fatal("optimizer state berubah oleh restore yang ditolak")
	}
	afterSamplerState, _ := target.sampler.MarshalState()
	if string(afterSamplerState) != string(beforeSamplerState) {
		t.Fatal("sampler state berubah oleh restore yang ditolak")
	}
	afterSchedState, _ := target.sched.(optim.StatefulScheduler).MarshalState()
	if string(afterSchedState) != string(beforeSchedState) {
		t.Fatal("scheduler state berubah oleh restore yang ditolak")
	}
}

func TestT34LoadedRestoreCorruptAndMissingLeaveState(t *testing.T) {
	identity := t34Identity()
	source, _ := t34CheckpointRecipe(t, 1, 7, 7, 2, identity)
	if _, err := source.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	goodPath := filepath.Join(t.TempDir(), "good.bin")
	if err := source.Checkpoint(goodPath); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(goodPath)
	if err != nil {
		t.Fatal(err)
	}
	corruptPath := filepath.Join(t.TempDir(), "corrupt.bin")
	corrupted := append([]byte(nil), raw...)
	corrupted[len(corrupted)/2] ^= 0xFF
	if err := os.WriteFile(corruptPath, corrupted, 0o600); err != nil {
		t.Fatal(err)
	}

	target, targetModel := t34CheckpointRecipe(t, 1, 42, 42, 2, identity)
	before := t34SnapshotAll(t, targetModel)
	if err := target.Restore(corruptPath); err == nil {
		t.Fatal("checkpoint korup diterima")
	}
	if err := target.Restore(filepath.Join(t.TempDir(), "tidak-ada.bin")); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("missing checkpoint err=%v, want ErrInvalidState", err)
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, targetModel), before); diff != 0 {
		t.Fatalf("param berubah oleh load gagal: diff=%g", diff)
	}
}

func TestT34LoadedFailedSaveLeavesNoPartialFile(t *testing.T) {
	identity := t34Identity()
	recipe, _ := t34CheckpointRecipe(t, 1, 7, 7, 2, identity)
	if err := recipe.Checkpoint(filepath.Join(t.TempDir(), "dini.bin")); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("checkpoint sebelum train err=%v, want ErrInvalidState", err)
	}
	if _, err := recipe.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	regularFile := filepath.Join(dir, "file-biasa")
	if err := os.WriteFile(regularFile, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	badPath := filepath.Join(regularFile, "ckpt.bin")
	if err := recipe.Checkpoint(badPath); err == nil {
		t.Fatal("save ke path tidak valid diterima")
	}
	// Stat harus gagal: ENOENT di Windows, ENOTDIR di Linux (jalur
	// melewati berkas biasa). Keberhasilan stat berarti file terbit parsial.
	if _, err := os.Stat(badPath); err == nil {
		t.Fatalf("file parsial tersisa di %s", badPath)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".checkpoint-") {
			t.Fatalf("temp checkpoint tertinggal: %s", entry.Name())
		}
	}
}

func TestT34LoadedCancellationDiscardsPartialGroup(t *testing.T) {
	identity := t34Identity()
	ctx, cancel := context.WithCancel(context.Background())
	var callback Callback = CallbackFunc(func(cbCtx context.Context, hook string, args ...any) error {
		if hook == "OnBatchEnd" {
			cancel()
		}
		return nil
	})
	model := t34LoadedModel(t, nil)
	loader, sampler := t34CheckpointLoader(t, 7, 1)
	cfg := t34LoadedRecipeConfig()
	cfg.Epochs = 1
	cfg.GradientAccumulationSteps = 2
	recipe, err := NewLoadedModelRecipe(cfg, model, t34StubTokenizer{vocab: 259}, loader, sampler, identity, callback)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = recipe.Close() }()
	init := t34SnapshotAll(t, model)
	_, err = recipe.Train(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled train err=%v, want context.Canceled", err)
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, model), init); diff != 0 {
		t.Fatalf("kelompok parsial ter-cancel mengubah parameter: diff=%g", diff)
	}
	if recipe.trainer == nil || recipe.trainer.accumStep != 0 {
		t.Fatalf("accumulation state tidak dibuang setelah cancel: %+v", recipe.trainer)
	}
	// State pada batas yang bersih tetap dapat disimpan dan dipulihkan.
	path := filepath.Join(t.TempDir(), "after-cancel.bin")
	if err := recipe.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint setelah cancel: %v", err)
	}
	fresh, freshModel := t34CheckpointRecipe(t, 1, 99, 99, 2, identity)
	if err := fresh.Restore(path); err != nil {
		t.Fatalf("Restore after-cancel: %v", err)
	}
	if diff := t34MaxParamDiff(t34SnapshotAll(t, freshModel), init); diff != 0 {
		t.Fatalf("restore after-cancel tidak sama init: diff=%g", diff)
	}
}
