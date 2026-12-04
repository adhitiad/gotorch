package training

import (
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/nn"
)

func TestCheckpointRegressionFixtureV1(t *testing.T) {
	path := filepath.Join("testdata", "checkpoint_regression_v1.bin")
	cp, err := Load(path)
	if err != nil {
		t.Fatalf("Load fixture: %v", err)
	}
	if cp.Epoch != 5 {
		t.Fatalf("Epoch = %d, want 5", cp.Epoch)
	}
	if cp.Step != 100 {
		t.Fatalf("Step = %d, want 100", cp.Step)
	}
	if cp.LearningRate != 0.01 {
		t.Fatalf("LearningRate = %g, want 0.01", cp.LearningRate)
	}
	if cp.RNGSeed != 42 {
		t.Fatalf("RNGSeed = %d, want 42", cp.RNGSeed)
	}
	if cp.Metadata["notes"] != "fixture-v1" {
		t.Fatalf("Metadata[notes] = %q, want fixture-v1", cp.Metadata["notes"])
	}
	if cp.Model == nil {
		t.Fatal("Model state nil")
	}
	if cp.Optimizer == nil {
		t.Fatal("Optimizer state nil")
	}

	module := newTestCheckpointModule(t)
	if err := nn.LoadStateDict(module, cp.Model); err != nil {
		t.Fatalf("LoadStateDict: %v", err)
	}
}
