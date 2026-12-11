package training

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestRewardTrainerHeldOutEvaluation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatalf("RegisterOperations: %v", err)
	}

	baseParamValue, err := tensor.From[float32]([]float32{0.1}, 1)
	if err != nil {
		t.Fatalf("tensor base: %v", err)
	}
	baseParam, err := nn.NewParameter("w", baseParamValue, true)
	if err != nil {
		baseParamValue.Close()
		t.Fatalf("NewParameter base: %v", err)
	}
	baseParamValue.Close()
	defer baseParam.Close()
	base := &rewardFakeBase{sftTestModule: &sftTestModule{weight: baseParam}, tape: tape}

	rewardModel, err := NewRewardModel("rm", base, 1, dtype.Float32, rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatalf("NewRewardModel: %v", err)
	}
	defer rewardModel.Module.Close()

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	cfg := DefaultRewardTrainerConfig()
	cfg.Epochs = 25
	trainer, err := NewRewardTrainer(&cfg, rewardModel, optimizer, tape, ctx, nil, 2)
	if err != nil {
		t.Fatalf("NewRewardTrainer: %v", err)
	}

	trainPairs := []RewardPair{
		{Chosen: RewardSample{InputIDs: []int64{3}}, Rejected: RewardSample{InputIDs: []int64{1}}},
		{Chosen: RewardSample{InputIDs: []int64{3}}, Rejected: RewardSample{InputIDs: []int64{1}}},
	}
	if _, err := trainer.Train(context.Background(), trainPairs); err != nil {
		t.Fatalf("Train: %v", err)
	}

	heldOut := []RewardPair{
		{Chosen: RewardSample{InputIDs: []int64{4}}, Rejected: RewardSample{InputIDs: []int64{2}}},
		{Chosen: RewardSample{InputIDs: []int64{5}}, Rejected: RewardSample{InputIDs: []int64{2}}},
	}
	accuracy, err := trainer.EvaluateReward(context.Background(), heldOut)
	if err != nil {
		t.Fatalf("EvaluateReward held-out: %v", err)
	}
	if accuracy != 1.0 {
		t.Fatalf("akurasi held-out = %g, want 1.0", accuracy)
	}
	if metrics := trainer.Metrics(); metrics["steps"] == 0 || math.IsNaN(metrics["loss"]) {
		t.Fatalf("metrics reward tidak valid: %v", metrics)
	}
}

func TestCollectDPOSamples(t *testing.T) {
	newLoader := func(samples []data.Sample) *data.DataLoader {
		dataset := &recipeSliceDataset{samples: samples}
		t.Cleanup(func() { _ = dataset.Close() })
		sampler, err := data.NewSequentialSampler(int64(len(samples)))
		if err != nil {
			t.Fatalf("NewSequentialSampler: %v", err)
		}
		batcher, err := data.NewBatcher(10, data.KeepLast, data.DefaultCollate)
		if err != nil {
			t.Fatalf("NewBatcher: %v", err)
		}
		loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
		if err != nil {
			t.Fatalf("NewDataLoader: %v", err)
		}
		return loader
	}
	mkSample := func(chosenIDs []int64, chosenMask []bool, rejectedIDs []int64, rejectedMask []bool) data.Sample {
		sample, err := data.NewSample(map[string]any{
			"chosen_input_ids":   chosenIDs,
			"chosen_loss_mask":   chosenMask,
			"rejected_input_ids": rejectedIDs,
			"rejected_loss_mask": rejectedMask,
		})
		if err != nil {
			t.Fatalf("NewSample: %v", err)
		}
		return sample
	}

	loader := newLoader([]data.Sample{
		mkSample([]int64{9, 1, 2, 3}, []bool{false, false, true, true}, []int64{9, 1, 4, 5}, []bool{false, false, true, true}),
	})
	samples, err := CollectDPOSamples(context.Background(), loader)
	if err != nil {
		t.Fatalf("CollectDPOSamples: %v", err)
	}
	if len(samples) != 1 {
		t.Fatalf("jumlah sampel = %d, want 1", len(samples))
	}
	got := samples[0]
	if fmt.Sprint(got.PromptIDs) != fmt.Sprint([]int64{9, 1}) ||
		fmt.Sprint(got.ChosenIDs) != fmt.Sprint([]int64{2, 3}) ||
		fmt.Sprint(got.RejectedIDs) != fmt.Sprint([]int64{4, 5}) {
		t.Fatalf("sampel hasil = %+v", got)
	}

	mismatchLoader := newLoader([]data.Sample{
		mkSample([]int64{9, 1, 2}, []bool{false, true, true}, []int64{8, 1, 2}, []bool{false, true, true}),
	})
	if _, err := CollectDPOSamples(context.Background(), mismatchLoader); err == nil {
		t.Fatal("prefix prompt berbeda harus ditolak")
	}

	noCompletionLoader := newLoader([]data.Sample{
		mkSample([]int64{9, 1, 2}, []bool{false, false, false}, []int64{9, 1, 2}, []bool{false, false, true}),
	})
	if _, err := CollectDPOSamples(context.Background(), noCompletionLoader); err == nil {
		t.Fatal("mask tanpa token completion harus ditolak")
	}
}
