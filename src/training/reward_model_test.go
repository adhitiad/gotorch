package training

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestRewardModelConfigValidate menguji validasi konfigurasi RewardTrainer.
func TestRewardTrainerConfigValidate(t *testing.T) {
	// Valid
	if err := DefaultRewardTrainerConfig().Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}

	// Epochs <= 0
	cfg := DefaultRewardTrainerConfig()
	cfg.Epochs = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero epochs should be rejected")
	}

	// LearningRate <= 0
	cfg = DefaultRewardTrainerConfig()
	cfg.LearningRate = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("zero learning rate should be rejected")
	}
}

// TestNewRewardTrainerValidation menguji validasi konstruktor RewardTrainer.
func TestNewRewardTrainerValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	// Buat model dummy
	model := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	model.weight, _ = nn.NewParameter("weight", w, true)

	// Buat value head
	valueHead, _ := nn.NewLinear("value_head", nn.LinearConfig{
		In:    2,
		Out:   1,
		DType: dtype.Float32,
		Bias:  true,
	})

	// Buat reward model
	rewardModel := &RewardModel{
		Module:    &nn.ModuleBase{},
		valueHead: valueHead,
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})

	// Nil config
	if _, err := NewRewardTrainer(nil, rewardModel, opt, tape, ctx, nil, 1); err == nil {
		t.Fatal("nil config should be rejected")
	}

	// Nil model
	if _, err := NewRewardTrainer(&RewardTrainerConfig{}, nil, opt, tape, ctx, nil, 1); err == nil {
		t.Fatal("nil model should be rejected")
	}

	// Nil optimizer
	if _, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, nil, tape, ctx, nil, 1); err == nil {
		t.Fatal("nil optimizer should be rejected")
	}

	// Nil tape
	if _, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, opt, nil, ctx, nil, 1); err == nil {
		t.Fatal("nil tape should be rejected")
	}

	// Nil ctx
	if _, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, opt, tape, nil, nil, 1); err == nil {
		t.Fatal("nil ctx should be rejected")
	}

	// Zero numBatches
	if _, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, opt, tape, ctx, nil, 0); err == nil {
		t.Fatal("zero numBatches should be rejected")
	}
}

// TestRewardTrainerNilReceiver menguji metode dengan receiver nil.
func TestRewardTrainerNilReceiver(t *testing.T) {
	var rt *RewardTrainer
	if _, err := rt.Train(context.Background(), nil); err == nil {
		t.Fatal("nil receiver Train should be rejected")
	}
}

// TestComputeRewardLoss menguji fungsi computeRewardLoss.
func TestComputeRewardLoss(t *testing.T) {
	// chosen lebih tinggi dari rejected, loss harus rendah
	loss := computeRewardLoss(2.0, 1.0)
	if loss >= 0.5 {
		t.Fatalf("loss = %g, should be < 0.5 when chosen > rejected", loss)
	}

	// chosen lebih rendah dari rejected, loss harus tinggi
	loss = computeRewardLoss(1.0, 2.0)
	if loss <= 0.5 {
		t.Fatalf("loss = %g, should be > 0.5 when chosen < rejected", loss)
	}

	// chosen sama dengan rejected, loss harus sekitar 0.693 (log(2))
	loss = computeRewardLoss(1.0, 1.0)
	if loss < 0.68 || loss > 0.70 {
		t.Fatalf("loss = %g, should be ~0.693 when chosen == rejected", loss)
	}
}

// TestSortRewardSamples menguji pengurutan samples berdasarkan score.
func TestSortRewardSamples(t *testing.T) {
	samples := []RewardSample{
		{Score: 0.1},
		{Score: 0.5},
		{Score: 0.3},
		{Score: 0.8},
	}

	sorted := sortRewardSamples(samples)
	if len(sorted) != 4 {
		t.Fatalf("sorted length = %d, want 4", len(sorted))
	}
	if sorted[0].Score != 0.8 {
		t.Fatalf("sorted[0].Score = %g, want 0.8", sorted[0].Score)
	}
	if sorted[3].Score != 0.1 {
		t.Fatalf("sorted[3].Score = %g, want 0.1", sorted[3].Score)
	}
}

// TestFilterLowScoreSamples menguji filter low score samples.
func TestFilterLowScoreSamples(t *testing.T) {
	samples := []RewardSample{
		{Score: 0.1},
		{Score: 0.5},
		{Score: 0.3},
		{Score: 0.8},
	}

	filtered := filterLowScoreSamples(samples, 0.5)
	if len(filtered) != 2 {
		t.Fatalf("filtered length = %d, want 2", len(filtered))
	}
	if filtered[0].Score != 0.5 {
		t.Fatalf("filtered[0].Score = %g, want 0.5", filtered[0].Score)
	}
	if filtered[1].Score != 0.8 {
		t.Fatalf("filtered[1].Score = %g, want 0.8", filtered[1].Score)
	}
}

// TestBalanceRewardSamples menguji pembalangan pasangan chosen/rejected.
func TestBalanceRewardSamples(t *testing.T) {
	chosen := []RewardSample{
		{Score: 0.8},
		{Score: 0.7},
	}
	rejected := []RewardSample{
		{Score: 0.1},
		{Score: 0.2},
		{Score: 0.3},
	}

	pairs := balanceRewardSamples(chosen, rejected)
	if len(pairs) != 2 {
		t.Fatalf("pairs length = %d, want 2", len(pairs))
	}
	if pairs[0].Chosen.Score != 0.8 {
		t.Fatalf("pairs[0].Chosen.Score = %g, want 0.8", pairs[0].Chosen.Score)
	}
	if pairs[1].Chosen.Score != 0.7 {
		t.Fatalf("pairs[1].Chosen.Score = %g, want 0.7", pairs[1].Chosen.Score)
	}
}

// TestComputeRewardLossEdgeCases menguji edge cases untuk computeRewardLoss.
func TestComputeRewardLossEdgeCases(t *testing.T) {
	// chosen sangat tinggi, rejected sangat rendah
	loss := computeRewardLoss(10.0, -10.0)
	if loss > 0.1 {
		t.Fatalf("loss = %g, should be near 0 when chosen >> rejected", loss)
	}

	// chosen sangat rendah, rejected sangat tinggi
	loss = computeRewardLoss(-10.0, 10.0)
	if loss < 10.0 {
		t.Fatalf("loss = %g, should be > 10 when chosen << rejected", loss)
	}
}

// TestRewardTrainerEmptyPairs menguji reward trainer dengan pasangan kosong.
func TestRewardTrainerEmptyPairs(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	model := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	model.weight, _ = nn.NewParameter("weight", w, true)

	valueHead, _ := nn.NewLinear("value_head", nn.LinearConfig{
		In:    2,
		Out:   1,
		DType: dtype.Float32,
		Bias:  true,
	})

	rewardModel := &RewardModel{
		Module:    &nn.ModuleBase{},
		valueHead: valueHead,
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})

	trainer, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, opt, tape, ctx, nil, 1)
	if err != nil {
		t.Fatalf("NewRewardTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background(), []RewardPair{})
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1", result.EpochsCompleted)
	}
	if result.FinalLoss != 0 {
		t.Fatalf("FinalLoss = %g, want 0", result.FinalLoss)
	}
}

// TestRewardTrainerEvaluateReward menguji evaluasi reward model.
func TestRewardTrainerEvaluateReward(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	model := &sftTestModule{}
	w, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	model.weight, _ = nn.NewParameter("weight", w, true)

	valueHead, _ := nn.NewLinear("value_head", nn.LinearConfig{
		In:    2,
		Out:   1,
		DType: dtype.Float32,
		Bias:  true,
	})

	rewardModel := &RewardModel{
		Module:    &nn.ModuleBase{},
		valueHead: valueHead,
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})

	trainer, err := NewRewardTrainer(&RewardTrainerConfig{}, rewardModel, opt, tape, ctx, nil, 1)
	if err != nil {
		t.Fatalf("NewRewardTrainer: %v", err)
	}

	pairs := []RewardPair{
		{
			Chosen:   RewardSample{InputIDs: []int64{1, 2}, Score: 0.8},
			Rejected: RewardSample{InputIDs: []int64{1, 3}, Score: 0.2},
		},
	}

	accuracy, err := trainer.EvaluateReward(context.Background(), pairs)
	if err != nil {
		t.Fatalf("EvaluateReward: %v", err)
	}
	if accuracy != 1.0 {
		t.Fatalf("accuracy = %g, want 1.0", accuracy)
	}
}

// TestRewardPair menguji struktur RewardPair.
func TestRewardPair(t *testing.T) {
	pair := RewardPair{
		Chosen:   RewardSample{InputIDs: []int64{1, 2}, Score: 0.8},
		Rejected: RewardSample{InputIDs: []int64{3, 4}, Score: 0.2},
	}
	if pair.Chosen.Score != 0.8 {
		t.Fatalf("pair.Chosen.Score = %g, want 0.8", pair.Chosen.Score)
	}
	if pair.Rejected.Score != 0.2 {
		t.Fatalf("pair.Rejected.Score = %g, want 0.2", pair.Rejected.Score)
	}
}
