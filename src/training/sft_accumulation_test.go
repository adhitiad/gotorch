package training

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func t34SnapshotAll(t *testing.T, model *transformer.DecoderOnlyModel) map[string][]float32 {
	t.Helper()
	out := make(map[string][]float32)
	for _, named := range model.Parameters() {
		values, err := tensor.Read[float32](named.Parameter.Value())
		if err != nil {
			t.Fatal(err)
		}
		out[named.Name] = append([]float32(nil), values...)
	}
	return out
}

func t34MaxParamDiff(a, b map[string][]float32) float64 {
	max := 0.0
	for name, av := range a {
		bv, ok := b[name]
		if !ok || len(av) != len(bv) {
			return math.Inf(1)
		}
		for i := range av {
			if d := math.Abs(float64(av[i] - bv[i])); d > max {
				max = d
			}
		}
	}
	return max
}

func t34SetAllParams(t *testing.T, model *transformer.DecoderOnlyModel, values map[string][]float32) {
	t.Helper()
	for _, named := range model.Parameters() {
		target := values[named.Name]
		err := named.Parameter.Update(func(current []float64) ([]float64, error) {
			out := make([]float64, len(target))
			for i, v := range target {
				out[i] = float64(v)
			}
			return out, nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

func t34StepTrainer(t *testing.T, model *transformer.DecoderOnlyModel, tape *autograd.Tape, opt optim.Optimizer, cfg SFTConfig, numBatches int64) *SFTTrainer {
	t.Helper()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	forwardFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		variable, err := tape.NewVariable(inputIDs, false)
		if err != nil {
			return nil, err
		}
		return model.Forward(ctx, variable, nil)
	}
	trainer, err := NewSFTTrainer(&cfg, model, opt, tape, ctx, forwardFn, nil, numBatches)
	if err != nil {
		t.Fatal(err)
	}
	return trainer
}

func t34SampleTokens(sample SFTSample) ([]int64, []int64) {
	ids := append([]int64(nil), sample.InputIDs...)
	ids = append(ids, sample.TargetIDs...)
	labels := make([]int64, len(ids))
	for i := range labels {
		labels[i] = data.LabelIgnoreIndex
	}
	copy(labels[len(sample.InputIDs):], sample.TargetIDs)
	return ids, labels
}

// t34ManualGrads menghitung gradien rata-rata per token untuk satu sampel
// pada parameter model saat ini, memakai forward/backward manual yang sama
// dengan jalur trainer (loss kausal T34.2).
func t34ManualGrads(t *testing.T, model *transformer.DecoderOnlyModel, tape *autograd.Tape, sample SFTSample) map[string][]float32 {
	t.Helper()
	ids, labels := t34SampleTokens(sample)
	ctx, logitsVar, _, grad, dims := t34ForwardLoss(t, model, tape, ids, 1, len(ids), nil, labels)
	gradTensor, err := tensor.From[float32](grad, dims...)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.BackwardWithGradient(context.Background(), logitsVar, gradTensor); err != nil {
		gradTensor.Close()
		t.Fatal(err)
	}
	gradTensor.Close()
	out := make(map[string][]float32)
	for _, named := range model.Parameters() {
		gt, err := ctx.Gradient(named.Parameter)
		if err != nil {
			t.Fatalf("manual grad %s: %v", named.Name, err)
		}
		values, err := tensor.Read[float32](gt)
		_ = gt.Close()
		if err != nil {
			t.Fatal(err)
		}
		out[named.Name] = append([]float32(nil), values...)
	}
	if err := tape.ZeroGrad(); err != nil {
		t.Fatal(err)
	}
	return out
}

func t34RunTrainerSamples(t *testing.T, samples []SFTSample, accum int, epochs int, lr float64, clip float64) (map[string][]float32, *SFTTrainer, *transformer.DecoderOnlyModel) {
	t.Helper()
	model, tape, _ := t34GradientModel(t)
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: lr})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = opt.Close() })
	cfg := SFTConfig{Epochs: epochs, LearningRate: lr, MaxSeqLength: 16, GradientAccumulationSteps: accum, GradientClipNorm: clip}
	trainer := t34StepTrainer(t, model, tape, opt, cfg, int64(len(samples)))
	if _, err := trainer.Train(context.Background(), samples); err != nil {
		t.Fatal(err)
	}
	return t34SnapshotAll(t, model), trainer, model
}

func TestT34AccumulationOrderInvariantAndTokenWeighted(t *testing.T) {
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	s2 := SFTSample{InputIDs: []int64{3, 2, 1}, TargetIDs: []int64{6}}
	finalAB, _, _ := t34RunTrainerSamples(t, []SFTSample{s1, s2}, 2, 1, 0.05, 0)
	finalBA, _, _ := t34RunTrainerSamples(t, []SFTSample{s2, s1}, 2, 1, 0.05, 0)
	orderDiff := t34MaxParamDiff(finalAB, finalBA)
	t.Logf("order invariance maxdiff=%g", orderDiff)
	if orderDiff > 1e-5 {
		t.Fatalf("akumulasi tidak invarian urutan: diff=%g (oracle T34.0 O6 = 0.0965)", orderDiff)
	}

	// Referensi token-weighted manual pada init yang sama.
	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	g1 := t34ManualGrads(t, model, tape, s1)
	g2 := t34ManualGrads(t, model, tape, s2)
	expected := make(map[string][]float32, len(init))
	for name, initVals := range init {
		row := make([]float32, len(initVals))
		for i, v := range initVals {
			weighted := (2*float64(g1[name][i]) + float64(g2[name][i])) / 3
			row[i] = float32(float64(v) - 0.05*weighted)
		}
		expected[name] = row
	}
	refDiff := t34MaxParamDiff(finalAB, expected)
	t.Logf("token-weighted reference maxdiff=%g", refDiff)
	if refDiff > 1e-4 {
		t.Fatalf("akumulasi bukan token-weighted mean: diff=%g vs referensi manual", refDiff)
	}
}

func TestT34AccumulationPartialGroupFlush(t *testing.T) {
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	s2 := SFTSample{InputIDs: []int64{3, 2, 1}, TargetIDs: []int64{6}}
	s3 := SFTSample{InputIDs: []int64{2, 4, 6}, TargetIDs: []int64{7}}
	const lr = 0.05
	final, trainer, _ := t34RunTrainerSamples(t, []SFTSample{s1, s2, s3}, 2, 1, lr, 0)
	if trainer.accumStep != 0 {
		t.Fatalf("accumStep=%d setelah Train, want 0 (flush epoch akhir)", trainer.accumStep)
	}

	model, tape, _ := t34GradientModel(t)
	init := t34SnapshotAll(t, model)
	g1 := t34ManualGrads(t, model, tape, s1)
	g2 := t34ManualGrads(t, model, tape, s2)
	afterFirstGroup := make(map[string][]float32, len(init))
	for name, initVals := range init {
		row := make([]float32, len(initVals))
		for i, v := range initVals {
			weighted := (2*float64(g1[name][i]) + float64(g2[name][i])) / 3
			row[i] = float32(float64(v) - lr*weighted)
		}
		afterFirstGroup[name] = row
	}
	t34SetAllParams(t, model, afterFirstGroup)
	g3 := t34ManualGrads(t, model, tape, s3)
	expected := make(map[string][]float32, len(init))
	for name, midVals := range afterFirstGroup {
		row := make([]float32, len(midVals))
		for i, v := range midVals {
			row[i] = v - float32(lr*float64(g3[name][i]))
		}
		expected[name] = row
	}
	diff := t34MaxParamDiff(final, expected)
	t.Logf("partial flush vs manual two-group reference maxdiff=%g", diff)
	if diff > 1e-4 {
		t.Fatalf("flush parsial tidak cocok referensi: diff=%g", diff)
	}
}

func TestT34AccumulationEpochFlushEqualsAccum1(t *testing.T) {
	s1 := SFTSample{InputIDs: []int64{1, 2, 3}, TargetIDs: []int64{4, 5}}
	finalAccum2, _, _ := t34RunTrainerSamples(t, []SFTSample{s1}, 2, 2, 0.05, 0)
	finalAccum1, _, _ := t34RunTrainerSamples(t, []SFTSample{s1}, 1, 2, 0.05, 0)
	diff := t34MaxParamDiff(finalAccum2, finalAccum1)
	t.Logf("epoch flush accum2 vs accum1 maxdiff=%g", diff)
	if diff > 1e-5 {
		t.Fatalf("flush akhir epoch tidak setara accum=1: diff=%g", diff)
	}
}
