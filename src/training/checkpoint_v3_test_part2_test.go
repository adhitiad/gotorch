package training

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestRestoreAllRollbackOnMismatch(t *testing.T) {
	module := newTestCheckpointModule(t)
	parameters := optim.Parameters(module)
	modelSnapshot, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	// Optimizer yang benar untuk checkpoint model.
	goodOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer goodOpt.Close()
	goodOptBytes, err := goodOpt.MarshalState(parameters)
	if err != nil {
		t.Fatalf("MarshalState benar: %v", err)
	}

	// Target scheduler sudah melangkah sekali; checkpoint membawa state
	// scheduler yang sudah melangkah dua kali.
	targetScheduler, err := optim.CosineSchedule(0.1, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule: %v", err)
	}
	recorder := &schedulerRecorder{}
	if err := targetScheduler.Step(recorder); err != nil {
		t.Fatalf("Step scheduler target: %v", err)
	}
	schedulerLRBefore := targetScheduler.LastLearningRate()
	sourceScheduler, err := optim.CosineSchedule(0.1, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule sumber: %v", err)
	}
	for i := 0; i < 2; i++ {
		if err := sourceScheduler.Step(recorder); err != nil {
			t.Fatalf("Step scheduler sumber %d: %v", i, err)
		}
	}
	schedState, err := sourceScheduler.(optim.StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatalf("MarshalState scheduler: %v", err)
	}

	// Sampler target dengan seed salah; rollback harus mengembalikannya.
	targetSampler, err := data.NewRandomSampler(12, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	sourceSampler, err := data.NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler sumber: %v", err)
	}
	samplerState, err := sourceSampler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState sampler: %v", err)
	}
	ctx := context.Background()
	samplerIndexBefore, err := targetSampler.Index(ctx, 0)
	if err != nil {
		t.Fatalf("Index sampler sebelum: %v", err)
	}

	// Ubah bobot modul setelah snapshot checkpoint dibuat: inilah state
	// yang harus dipertahankan rollback.
	mutatedWeight := []float32{10, 20, 30, 40}
	if err := tensor.Write(module.weight.Value(), mutatedWeight); err != nil {
		t.Fatalf("mutasi weight: %v", err)
	}
	mutatedBias := []float32{7, 8}
	if err := tensor.Write(module.bias.Value(), mutatedBias); err != nil {
		t.Fatalf("mutasi bias: %v", err)
	}

	// Optimizer state yang sengaja tidak cocok ukurannya.
	otherTensor, err := tensor.From[float32]([]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}, 4, 4)
	if err != nil {
		t.Fatalf("tensor lain: %v", err)
	}
	otherParam, err := nn.NewParameter("ckpt.weight", otherTensor, true)
	if err != nil {
		otherTensor.Close()
		t.Fatalf("NewParameter lain: %v", err)
	}
	otherTensor.Close()
	defer otherParam.Close()
	biasParam := parameters[0].Parameter
	// parameters terurut nama: ckpt.bias sebelum ckpt.weight.
	if parameters[0].Name == "ckpt.weight" {
		biasParam = parameters[1].Parameter
	}
	wrongOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD salah: %v", err)
	}
	defer wrongOpt.Close()
	wrongBytes, err := wrongOpt.MarshalState([]optim.Param{
		{Name: "ckpt.weight", Parameter: otherParam},
		{Name: "ckpt.bias", Parameter: biasParam},
	})
	if err != nil {
		t.Fatalf("MarshalState salah: %v", err)
	}

	cp := NewCheckpoint(1, 8, 0.01, 42, modelSnapshot)
	cp.Optimizer = wrongBytes
	cp.WithSchedulerState(schedState)
	cp.WithSamplerState(samplerState)
	path := filepath.Join(t.TempDir(), "rollback.bin")
	if err := cp.Save(path); err != nil {
		t.Fatalf("Save checkpoint: %v", err)
	}
	_ = goodOptBytes

	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}

	targetOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.03, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD target: %v", err)
	}
	defer targetOpt.Close()

	restoreErr := result.RestoreAll(module, targetOpt, parameters, targetScheduler, targetSampler)
	if restoreErr == nil {
		t.Fatal("RestoreAll dengan optimizer state tidak cocok harus gagal")
	}

	weightAfter, err := tensor.Read[float32](module.weight.Value())
	if err != nil {
		t.Fatalf("baca weight setelah rollback: %v", err)
	}
	for i, want := range mutatedWeight {
		if weightAfter[i] != want {
			t.Fatalf("weight[%d] setelah rollback = %g, want nilai mutasi %g (model tidak boleh berubah)", i, weightAfter[i], want)
		}
	}
	biasAfter, err := tensor.Read[float32](module.bias.Value())
	if err != nil {
		t.Fatalf("baca bias setelah rollback: %v", err)
	}
	for i, want := range mutatedBias {
		if biasAfter[i] != want {
			t.Fatalf("bias[%d] setelah rollback = %g, want %g", i, biasAfter[i], want)
		}
	}
	if targetScheduler.LastLearningRate() != schedulerLRBefore {
		t.Fatalf("scheduler LR berubah setelah rollback: %g -> %g", schedulerLRBefore, targetScheduler.LastLearningRate())
	}
	samplerIndexAfter, err := targetSampler.Index(ctx, 0)
	if err != nil {
		t.Fatalf("Index sampler sesudah: %v", err)
	}
	if samplerIndexAfter != samplerIndexBefore {
		t.Fatalf("sampler berubah setelah rollback: Index(0) %d -> %d", samplerIndexBefore, samplerIndexAfter)
	}
	if targetOpt.LearningRate() != 0.03 {
		t.Fatalf("LR optimizer berubah setelah rollback: %g, want 0.03", targetOpt.LearningRate())
	}
}
