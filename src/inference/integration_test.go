package inference

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

// simpleTestModule adalah modul sederhana untuk integrasi test.
type simpleTestModule struct {
	weight *nn.Parameter
}

var _ nn.Module = (*simpleTestModule)(nil)

func (m *simpleTestModule) Name() string { return "simpleTestModule" }
func (m *simpleTestModule) Parameters() []nn.NamedParameter {
	if m.weight == nil {
		return nil
	}
	return []nn.NamedParameter{{Name: "weight", Parameter: m.weight}}
}
func (m *simpleTestModule) Buffers() []nn.NamedBuffer { return nil }
func (m *simpleTestModule) Train(enabled bool)        {}
func (m *simpleTestModule) IsTraining() bool          { return true }
func (m *simpleTestModule) Close() error              { return nil }

// TestIntegrationSaveLoadInfer menguji alur: buat model → simpan checkpoint →
// muat checkpoint → inferensi. Ini memverifikasi P08-009 (train-save-load-resume-infer).
func TestIntegrationSaveLoadInfer(t *testing.T) {
	dir := t.TempDir()
	checkpointPath := filepath.Join(dir, "checkpoint.bin")

	// Buat model sederhana dengan parameter
	module := &simpleTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	module.weight, _ = nn.NewParameter("weight", w, true)

	// Buat state model
	modelState, err := nn.StateDictOf(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	// Simpan checkpoint
	cp := training.NewCheckpoint(5, 100, 0.01, 42, modelState)
	cp.Optimizer = []byte{1, 2, 3, 4}
	cp.RNGDrawCount = 0
	cp.SchedulerStep = 0
	cp.SchedulerLR = 0.01
	if err := cp.Save(checkpointPath); err != nil {
		t.Fatalf("Save: %v", err)
	}

	// Muat checkpoint dari file
	cp2, err := training.Load(checkpointPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cp2.Epoch != 5 {
		t.Fatalf("Epoch = %d, want 5", cp2.Epoch)
	}
	if cp2.Step != 100 {
		t.Fatalf("Step = %d, want 100", cp2.Step)
	}
	if cp2.LearningRate != 0.01 {
		t.Fatalf("LearningRate = %g, want 0.01", cp2.LearningRate)
	}
	if cp2.RNGSeed != 42 {
		t.Fatalf("RNGSeed = %d, want 42", cp2.RNGSeed)
	}
	if len(cp2.Optimizer) != 4 {
		t.Fatalf("optimizer length = %d, want 4", len(cp2.Optimizer))
	}
	if cp2.Model == nil {
		t.Fatal("Model state is nil")
	}

	// Resume: buat model baru dan muat state
	module2 := &simpleTestModule{}
	w2, err := tensor.From[float32]([]float32{0, 0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	module2.weight, _ = nn.NewParameter("weight", w2, true)
	if err := nn.LoadStateDict(module2, cp2.Model); err != nil {
		t.Fatalf("LoadStateDict: %v", err)
	}

	// Verifikasi state model telah dimuat
	wVal := module2.weight.Value()
	wValues, err := tensor.Read[float32](wVal)
	wVal.Close()
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if len(wValues) != 2 {
		t.Fatalf("expected 2 weight values, got %d", len(wValues))
	}
	if wValues[0] != 1.0 || wValues[1] != 2.0 {
		t.Fatalf("weight values = %v, want [1 2]", wValues)
	}

	// Buat inference session dan jalankan inferensi
	session, err := NewSession(2, 10, dummyInfer)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()

	resultCh, err := session.Submit(context.Background(), 10)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	inferResult := <-resultCh
	if inferResult.Err != nil {
		t.Fatalf("inferResult.Err = %v", inferResult.Err)
	}
	if inferResult.Data != 20 {
		t.Fatalf("inferResult.Data = %v, want 20", inferResult.Data)
	}

	// Bersihkan file checkpoint
	if err := os.Remove(checkpointPath); err != nil {
		t.Fatalf("Remove: %v", err)
	}
}
