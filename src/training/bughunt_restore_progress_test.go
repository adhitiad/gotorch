package training

import (
	"context"
	"path/filepath"
	"testing"
)

func readCheckpointProgress(t *testing.T, path string) (int64, int64) {
	t.Helper()
	result, err := NewResumeManager(path).Resume()
	if err != nil {
		t.Fatalf("Resume(%s): %v", path, err)
	}
	if !result.Resumed {
		t.Fatalf("checkpoint %s not resumed", path)
	}
	return result.Checkpoint.Epoch, result.Checkpoint.Step
}

// Regresi D5-1 (MLP): Restore harus memulihkan progres Epoch/Step
// sehingga Checkpoint segera sesudah Restore menulis lineage yang
// sama, dan training lanjutan mengakumulasikannya.
func TestMLPRestorePreservesEpochStepProgress(t *testing.T) {
	loader, sampler := newMLPFixtureLoader(t, 7)
	part, err := NewMLPRegressor(mlpTestConfig(2, 7), 1, 8, loader, sampler, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer part.Close()
	if _, err := part.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	p1 := filepath.Join(t.TempDir(), "mlp1.bin")
	if err := part.Checkpoint(p1); err != nil {
		t.Fatal(err)
	}
	epoch, step := readCheckpointProgress(t, p1)
	if epoch != 2 || step != 4 {
		t.Fatalf("p1 progress = (epoch %d, step %d), want (2, 4)", epoch, step)
	}

	resumedLoader, resumedSampler := newMLPFixtureLoader(t, 99)
	resumed, err := NewMLPRegressor(mlpTestConfig(2, 999), 1, 8, resumedLoader, resumedSampler, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resumed.Close()
	if err := resumed.Restore(p1); err != nil {
		t.Fatal(err)
	}
	p2 := filepath.Join(t.TempDir(), "mlp2.bin")
	if err := resumed.Checkpoint(p2); err != nil {
		t.Fatalf("Checkpoint immediately after Restore: %v", err)
	}
	epoch, step = readCheckpointProgress(t, p2)
	if epoch != 2 || step != 4 {
		t.Fatalf("p2 (immediate after Restore) progress = (epoch %d, step %d), want (2, 4)", epoch, step)
	}

	if _, err := resumed.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	p3 := filepath.Join(t.TempDir(), "mlp3.bin")
	if err := resumed.Checkpoint(p3); err != nil {
		t.Fatal(err)
	}
	epoch, step = readCheckpointProgress(t, p3)
	if epoch != 4 || step != 8 {
		t.Fatalf("p3 (after resumed train) progress = (epoch %d, step %d), want cumulative (4, 8)", epoch, step)
	}
}

// Regresi D5-1 (Transformer): Restore harus mengisi totalBatches dan
// lastResult seperti LoadedModelRecipe, sehingga Checkpoint segera
// sesudah Restore berhasil dengan lineage yang sama.
func TestTransformerRestorePreservesEpochStepProgress(t *testing.T) {
	loader, sampler := newTransformerFixtureLoader(t, 7)
	partCfg, partModelCfg := transformerTestConfig(2, 7)
	part, err := NewTransformerRecipe(partCfg, partModelCfg, loader, sampler, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer part.Close()
	if _, err := part.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	p1 := filepath.Join(t.TempDir(), "lm1.bin")
	if err := part.Checkpoint(p1); err != nil {
		t.Fatal(err)
	}
	epoch, step := readCheckpointProgress(t, p1)
	if epoch != 2 || step != 12 {
		t.Fatalf("p1 progress = (epoch %d, step %d), want (2, 12)", epoch, step)
	}

	resumedLoader, resumedSampler := newTransformerFixtureLoader(t, 99)
	resumedCfg, resumedModelCfg := transformerTestConfig(2, 999)
	resumed, err := NewTransformerRecipe(resumedCfg, resumedModelCfg, resumedLoader, resumedSampler, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resumed.Close()
	if err := resumed.Restore(p1); err != nil {
		t.Fatal(err)
	}
	p2 := filepath.Join(t.TempDir(), "lm2.bin")
	if err := resumed.Checkpoint(p2); err != nil {
		t.Fatalf("Checkpoint immediately after Restore: %v", err)
	}
	epoch, step = readCheckpointProgress(t, p2)
	if epoch != 2 || step != 12 {
		t.Fatalf("p2 (immediate after Restore) progress = (epoch %d, step %d), want (2, 12)", epoch, step)
	}

	if _, err := resumed.Train(context.Background()); err != nil {
		t.Fatal(err)
	}
	p3 := filepath.Join(t.TempDir(), "lm3.bin")
	if err := resumed.Checkpoint(p3); err != nil {
		t.Fatal(err)
	}
	epoch, step = readCheckpointProgress(t, p3)
	if epoch != 4 || step != 24 {
		t.Fatalf("p3 (after resumed train) progress = (epoch %d, step %d), want cumulative (4, 24)", epoch, step)
	}
}
