package training

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// testResumeModule adalah modul sederhana untuk uji resume.
type testResumeModule struct {
	*nn.ModuleBase
	weight *nn.Parameter
}

func newTestResumeModule(t *testing.T) *testResumeModule {
	base, err := nn.NewModule("resume")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	w, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	wp, err := nn.NewParameter("weight", w, true)
	if err != nil {
		w.Close()
		t.Fatalf("nn.NewParameter: %v", err)
	}
	base.RegisterParameter("weight", wp)
	return &testResumeModule{ModuleBase: base, weight: wp}
}

// TestResumeManagerNoCheckpoint menguji resume saat tidak ada checkpoint.
func TestResumeManagerNoCheckpoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "no-checkpoint.bin")
	rm := NewResumeManager(path)

	if rm.CheckpointExists() {
		t.Fatal("CheckpointExists should be false for missing file")
	}

	result, err := rm.Resume()
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if result.Resumed {
		t.Fatal("Resumed should be false when no checkpoint exists")
	}
	if result.EpochFollowing != 1 {
		t.Fatalf("EpochFollowing = %d, want 1", result.EpochFollowing)
	}
	if result.StepFollowing != 0 {
		t.Fatalf("StepFollowing = %d, want 0", result.StepFollowing)
	}
}

// TestResumeManagerWithCheckpoint menguji resume dari checkpoint yang valid.
func TestResumeManagerWithCheckpoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "resume.bin")

	module := newTestResumeModule(t)
	model, err := nn.StateDictOf(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	cp := NewCheckpoint(3, 50, 0.01, 42, model)
	cp.RNGDrawCount = 100
	cp.SchedulerStep = 10
	cp.SchedulerLR = 0.005
	if err := cp.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}

	rm := NewResumeManager(path)
	if !rm.CheckpointExists() {
		t.Fatal("CheckpointExists should be true for existing file")
	}

	result, err := rm.Resume()
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if !result.Resumed {
		t.Fatal("Resumed should be true when checkpoint exists")
	}
	if result.EpochFollowing != 4 {
		t.Fatalf("EpochFollowing = %d, want 4", result.EpochFollowing)
	}
	if result.StepFollowing != 51 {
		t.Fatalf("StepFollowing = %d, want 51", result.StepFollowing)
	}

	// Verifikasi RestoreModel.
	module2 := newTestResumeModule(t)
	if err := result.RestoreModel(module2); err != nil {
		t.Fatalf("RestoreModel: %v", err)
	}

	// Verifikasi RestoreSchedulerState.
	step, lr := result.RestoreSchedulerState()
	if step != 10 {
		t.Fatalf("scheduler step = %d, want 10", step)
	}
	if lr != 0.005 {
		t.Fatalf("scheduler LR = %g, want 0.005", lr)
	}

	// Verifikasi RestoreRNGState.
	rng := result.RestoreRNGState()
	if rng == nil {
		t.Fatal("RNG should not be nil")
	}
	_ = rng
}

// TestResumeManagerCorruptedCheckpoint menguji resume dari checkpoint rusak.
func TestResumeManagerCorruptedCheckpoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "corrupt.bin")

	// Tulis data yang rusak.
	if err := os.WriteFile(path, []byte("corrupt data"), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	rm := NewResumeManager(path)
	_, err := rm.Resume()
	if err == nil {
		t.Fatal("expected error for corrupted checkpoint")
	}
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("expected ErrInvalidState, got %v", err)
	}
}

// TestResumeManagerNilReceiver menguji receiver nol.
func TestResumeManagerNilReceiver(t *testing.T) {
	var rm *ResumeManager
	if _, err := rm.Resume(); err == nil {
		t.Fatal("nil receiver Resume should be rejected")
	}
}

// TestRestoreModelNil menguji RestoreModel dengan modul nol.
func TestRestoreModelNil(t *testing.T) {
	result := &ResumeResult{
		Checkpoint: &Checkpoint{},
	}
	if err := result.RestoreModel(nil); err == nil {
		t.Fatal("RestoreModel with nil module should be rejected")
	}
}

// TestRestoreOptimizerNil menguji RestoreOptimizer dengan optimizer nol.
func TestRestoreOptimizerNil(t *testing.T) {
	result := &ResumeResult{
		Checkpoint: &Checkpoint{},
	}
	if err := result.RestoreOptimizer(nil, nil); err == nil {
		t.Fatal("RestoreOptimizer with nil optimizer should be rejected")
	}
}

// TestRestoreRNGState menguji rekonstruksi state RNG.
func TestRestoreRNGState(t *testing.T) {
	cp := &Checkpoint{RNGSeed: 123, RNGDrawCount: 5}
	result := &ResumeResult{Checkpoint: cp}
	rng := result.RestoreRNGState()
	if rng == nil {
		t.Fatal("RNG should not be nil")
	}

	// RNG dengan seed yang sama dan draw count yang sama harus menghasilkan
	// nilai yang sama.
	rng2 := result.RestoreRNGState()
	if rng2 == nil {
		t.Fatal("second RNG should not be nil")
	}
	v1 := rng.Int63()
	v2 := rng2.Int63()
	if v1 != v2 {
		t.Fatalf("RNG values should match: %d vs %d", v1, v2)
	}
}

// TestRestoreSchedulerState menguji pemulihan state scheduler.
func TestRestoreSchedulerState(t *testing.T) {
	cp := &Checkpoint{SchedulerStep: 25, SchedulerLR: 0.003}
	result := &ResumeResult{Checkpoint: cp}
	step, lr := result.RestoreSchedulerState()
	if step != 25 {
		t.Fatalf("scheduler step = %d, want 25", step)
	}
	if lr != 0.003 {
		t.Fatalf("scheduler LR = %g, want 0.003", lr)
	}
}

// TestCheckpointValidate menguji validasi checkpoint.
func TestCheckpointValidate(t *testing.T) {
	// Nil checkpoint.
	if err := (*Checkpoint)(nil).Validate(); err == nil {
		t.Fatal("nil checkpoint Validate should be rejected")
	}

	// Model nil.
	cp := &Checkpoint{Version: 1, Epoch: 1, Step: 1, LearningRate: 0.01, RNGSeed: 42}
	if err := cp.Validate(); err == nil {
		t.Fatal("nil model Validate should be rejected")
	}

	// Epoch negatif.
	module := newTestResumeModule(t)
	model, _ := nn.StateDictOf(module)
	cp2 := NewCheckpoint(-1, 1, 0.01, 42, model)
	if err := cp2.Validate(); err == nil {
		t.Fatal("negative epoch Validate should be rejected")
	}

	// Step negatif.
	cp3 := NewCheckpoint(1, -1, 0.01, 42, model)
	if err := cp3.Validate(); err == nil {
		t.Fatal("negative step Validate should be rejected")
	}

	// Learning rate nol.
	cp4 := NewCheckpoint(1, 1, 0, 42, model)
	if err := cp4.Validate(); err == nil {
		t.Fatal("zero learning rate Validate should be rejected")
	}

	// Valid.
	cp5 := NewCheckpoint(1, 1, 0.01, 42, model)
	if err := cp5.Validate(); err != nil {
		t.Fatalf("valid checkpoint Validate: %v", err)
	}
}

// TestCleanPartialCheckpoint menguji penghapusan file checkpoint parsial.
func TestCleanPartialCheckpoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "partial.bin")

	// Buat file dummy.
	if err := os.WriteFile(path, []byte("dummy"), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	if err := CleanPartialCheckpoint(path); err != nil {
		t.Fatalf("CleanPartialCheckpoint: %v", err)
	}

	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("file should be removed after CleanPartialCheckpoint")
	}

	// Menghapus file yang tidak ada harus berhasil.
	if err := CleanPartialCheckpoint(filepath.Join(dir, "nonexistent.bin")); err != nil {
		t.Fatalf("CleanPartialCheckpoint nonexistent: %v", err)
	}

	// Path kosong harus ditolak.
	if err := CleanPartialCheckpoint(""); err == nil {
		t.Fatal("empty path CleanPartialCheckpoint should be rejected")
	}
}

// TestSaveResumePoint menguji fungsi pembantu save resume point.
func TestSaveResumePoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "resume-point.bin")

	module := newTestResumeModule(t)
	model, err := nn.StateDictOf(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	params := optim.Parameters(module)
	optState, err := opt.MarshalState(params)
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	if err := SaveResumePoint(path, 2, 30, 0.005, 99, 200, 5, 0.002, model, optState, nil); err != nil {
		t.Fatalf("SaveResumePoint: %v", err)
	}

	cp, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cp.Epoch != 2 {
		t.Fatalf("Epoch = %d, want 2", cp.Epoch)
	}
	if cp.Step != 30 {
		t.Fatalf("Step = %d, want 30", cp.Step)
	}
	if cp.LearningRate != 0.005 {
		t.Fatalf("LearningRate = %g, want 0.005", cp.LearningRate)
	}
	if cp.RNGSeed != 99 {
		t.Fatalf("RNGSeed = %d, want 99", cp.RNGSeed)
	}
	if cp.RNGDrawCount != 200 {
		t.Fatalf("RNGDrawCount = %d, want 200", cp.RNGDrawCount)
	}
	if cp.SchedulerStep != 5 {
		t.Fatalf("SchedulerStep = %d, want 5", cp.SchedulerStep)
	}
	if cp.SchedulerLR != 0.002 {
		t.Fatalf("SchedulerLR = %g, want 0.002", cp.SchedulerLR)
	}
	if len(cp.Optimizer) != len(optState) {
		t.Fatalf("optimizer length mismatch: %d vs %d", len(cp.Optimizer), len(optState))
	}
}

// TestResumeIntegrasiAutograd memastikan checkpoint bisa digunakan dengan autograd.
func TestResumeIntegrasiAutograd(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	module := newTestResumeModule(t)
	model, err := nn.StateDictOf(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	val, _ := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	param, _ := nn.NewParameter("w", val, true)
	val.Close()

	if _, err := ctx.Variable(param); err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}

	cp := NewCheckpoint(1, 1, 0.01, 42, model)
	if err := cp.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}
