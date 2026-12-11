package training

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// dpoRig membangun DPOTrainer deterministik kecil: policy adalah bias
// logits [vocab] yang dijumlahkan ke pola dasar per posisi.
type dpoRig struct {
	trainer *DPOTrainer
	param   *nn.Parameter
	tape    *autograd.Tape
}

func newDPORig(t *testing.T, policyPattern, refPattern []float32) *dpoRig {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	paramValue, err := tensor.From[float32]([]float32{0, 0, 0, 0}, 4)
	if err != nil {
		t.Fatalf("tensor param: %v", err)
	}
	param, err := nn.NewParameter("w", paramValue, true)
	if err != nil {
		paramValue.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	paramValue.Close()
	t.Cleanup(func() { _ = param.Close() })
	refValue, err := tensor.From[float32]([]float32{0, 0, 0, 0}, 4)
	if err != nil {
		t.Fatalf("tensor ref: %v", err)
	}
	refParam, err := nn.NewParameter("w", refValue, true)
	if err != nil {
		refValue.Close()
		t.Fatalf("NewParameter ref: %v", err)
	}
	refValue.Close()
	t.Cleanup(func() { _ = refParam.Close() })

	policyModel := &sftTestModule{weight: param}
	refModel := &sftTestModule{weight: refParam}

	makeForward := func(pattern []float32, p *nn.Parameter) SFTForwardFn {
		return func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
			meta, err := inputIDs.Metadata()
			if err != nil {
				return nil, err
			}
			seqLen := meta.Shape().Dims()[1]
			data := make([]float32, 0, seqLen*int64(len(pattern)))
			for s := int64(0); s < seqLen; s++ {
				data = append(data, pattern...)
			}
			baseTensor, err := tensor.From(data, int64(1), seqLen, int64(len(pattern)))
			if err != nil {
				return nil, err
			}
			baseVar, err := tape.NewVariable(baseTensor, false)
			_ = baseTensor.Close()
			if err != nil {
				return nil, err
			}
			paramVar, err := ctx.Variable(p)
			if err != nil {
				return nil, err
			}
			return tape.Add(baseVar, paramVar)
		}
	}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.5})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	t.Cleanup(func() { _ = optimizer.Close() })

	cfg := DefaultDPOSConfig()
	cfg.Epochs = 3
	cfg.Beta = 0.5
	trainer, err := NewDPOTrainer(&cfg, policyModel, refModel, optimizer, tape, ctx,
		makeForward(policyPattern, param), makeForward(refPattern, refParam), nil, 2)
	if err != nil {
		t.Fatalf("NewDPOTrainer: %v", err)
	}
	return &dpoRig{trainer: trainer, param: param, tape: tape}
}

func dpoTestSamples() []DPOSample {
	return []DPOSample{{PromptIDs: []int64{0}, ChosenIDs: []int64{1}, RejectedIDs: []int64{2}}}
}

func TestDPOTrainerMetricsDeterminismAndDirection(t *testing.T) {
	run := func() (*TrainResult, map[string]float64) {
		rig := newDPORig(t, []float32{0, 2, 0, 0}, []float32{0, 0, 2, 0})
		result, err := rig.trainer.Train(context.Background(), dpoTestSamples())
		if err != nil {
			t.Fatalf("Train: %v", err)
		}
		return result, rig.trainer.Metrics()
	}

	first, firstMetrics := run()
	second, _ := run()

	if len(first.EpochResults) != 3 {
		t.Fatalf("epok = %d, want 3", len(first.EpochResults))
	}
	for i := range first.EpochResults {
		if first.EpochResults[i].Loss != second.EpochResults[i].Loss {
			t.Fatalf("tidak deterministik epok %d: %g vs %g", i, first.EpochResults[i].Loss, second.EpochResults[i].Loss)
		}
	}
	if !(first.EpochResults[2].Loss < first.EpochResults[0].Loss) {
		t.Fatalf("loss DPO tidak menurun: %v", epochLosses(first))
	}
	if firstMetrics["steps"] != 6 {
		t.Fatalf("metrics steps = %g, want 6", firstMetrics["steps"])
	}
	if !(firstMetrics["reward_margin"] > 0) {
		t.Fatalf("reward_margin = %g, want positif", firstMetrics["reward_margin"])
	}
	if math.IsNaN(firstMetrics["log_ratio_mean"]) || math.IsInf(firstMetrics["log_ratio_mean"], 0) {
		t.Fatalf("log_ratio_mean tidak finite: %v", firstMetrics)
	}
}

func TestDPOTrainerRejectsNonFiniteLogits(t *testing.T) {
	rig := newDPORig(t, []float32{0, 2, 0, 0}, []float32{0, 0, 2, 0})
	// Ganti policy forward menjadi logits NaN melalui trainer baru dengan
	// forwardFn rusak: bangun trainer kedua di atas rig yang sama.
	tape := rig.tape
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	nanFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		meta, err := inputIDs.Metadata()
		if err != nil {
			return nil, err
		}
		seqLen := meta.Shape().Dims()[1]
		data := make([]float32, seqLen*4)
		for i := range data {
			data[i] = math.Float32frombits(0x7fc00000)
		}
		out, err := tensor.From(data, int64(1), seqLen, int64(4))
		if err != nil {
			return nil, err
		}
		v, err := tape.NewVariable(out, true)
		_ = out.Close()
		return v, err
	}
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()
	policyModel := &sftTestModule{weight: rig.param}
	refModel := &sftTestModule{weight: rig.param}
	cfg := DefaultDPOSConfig()
	broken, err := NewDPOTrainer(&cfg, policyModel, refModel, optimizer, tape, ctx, nanFn, nanFn, nil, 1)
	if err != nil {
		t.Fatalf("NewDPOTrainer: %v", err)
	}
	if _, err := broken.Train(context.Background(), dpoTestSamples()); !errors.Is(err, errs.ErrNonFiniteGradient) {
		t.Fatalf("Train logits NaN: %v, want ErrNonFiniteGradient", err)
	}
}

// ppoRig membangun PPOTrainer resources-free dengan policy bias logits,
// referensi pola tetap, dan value model modul checkpoint.
type ppoRig struct {
	trainer     *PPOTrainer
	tape        *autograd.Tape
	valueModule *testCheckpointModule
}

func newPPORig(t *testing.T, targetKL float64) *ppoRig {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatalf("RegisterOperations: %v", err)
	}

	paramValue, err := tensor.From[float32]([]float32{0, 0, 0, 0}, 4)
	if err != nil {
		t.Fatalf("tensor param: %v", err)
	}
	policyParam, err := nn.NewParameter("w", paramValue, true)
	if err != nil {
		paramValue.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	paramValue.Close()
	t.Cleanup(func() { _ = policyParam.Close() })
	policyModel := &sftTestModule{weight: policyParam}
	refModel := &sftTestModule{weight: policyParam}
	valueModule := newTestCheckpointModule(t)

	makeForward := func(pattern []float32) PPOForwardFn {
		return func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
			meta, err := inputIDs.Metadata()
			if err != nil {
				return nil, err
			}
			seqLen := meta.Shape().Dims()[1]
			data := make([]float32, 0, seqLen*4)
			for s := int64(0); s < seqLen; s++ {
				data = append(data, pattern...)
			}
			baseTensor, err := tensor.From(data, int64(1), seqLen, int64(4))
			if err != nil {
				return nil, err
			}
			baseVar, err := tape.NewVariable(baseTensor, false)
			_ = baseTensor.Close()
			if err != nil {
				return nil, err
			}
			paramVar, err := ctx.Variable(policyParam)
			if err != nil {
				return nil, err
			}
			return tape.Add(baseVar, paramVar)
		}
	}
	valueFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		return ctx.Variable(valueModule.bias)
	}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	t.Cleanup(func() { _ = optimizer.Close() })

	cfg := DefaultPPOConfig()
	cfg.Epochs = 2
	cfg.Beta = 0.1
	cfg.TargetKL = targetKL
	cfg.MaxSeqLength = 16
	// Trainer gabungan policy+value+ref tidak tersedia sebagai konstruktor
	// tunggal; rakit internal paket yang sama untuk test ini.
	trainer, err := newPPOTrainerInternal(&cfg, policyModel, valueModule, refModel,
		optimizer, tape, ctx, makeForward([]float32{0, 0, 3, 0}), valueFn,
		func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
			meta, err := inputIDs.Metadata()
			if err != nil {
				return nil, err
			}
			seqLen := meta.Shape().Dims()[1]
			data := make([]float32, 0, seqLen*4)
			for s := int64(0); s < seqLen; s++ {
				data = append(data, 0, 0, 0, 0)
			}
			baseTensor, err := tensor.From(data, int64(1), seqLen, int64(4))
			if err != nil {
				return nil, err
			}
			v, err := tape.NewVariable(baseTensor, false)
			_ = baseTensor.Close()
			return v, err
		}, nil, 2)
	if err != nil {
		t.Fatalf("newPPOTrainerInternal: %v", err)
	}
	return &ppoRig{trainer: trainer, tape: tape, valueModule: valueModule}
}

func TestPPOValueModelTrainsAndMetrics(t *testing.T) {
	rig := newPPORig(t, 0)
	samples := []PPOSample{{PromptIDs: []int64{0}, ResponseIDs: []int64{2}, Reward: 2.0}}
	result, err := rig.trainer.Train(context.Background(), samples)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 2 {
		t.Fatalf("EpochsCompleted = %d, want 2", result.EpochsCompleted)
	}
	biasValues, err := tensor.Read[float32](rig.valueModule.bias.Value())
	if err != nil {
		t.Fatalf("Read bias value: %v", err)
	}
	if !(biasValues[0] > 0.3) {
		t.Fatalf("value bias[0] = %g, want bergerak menuju reward 2 (>0.3)", biasValues[0])
	}
	metrics := rig.trainer.Metrics()
	if metrics["reward"] != 2.0 {
		t.Fatalf("metrics reward = %g, want 2", metrics["reward"])
	}
	if metrics["steps"] != 4 {
		t.Fatalf("metrics steps = %g, want 4", metrics["steps"])
	}
	if math.IsNaN(metrics["kl"]) || math.IsInf(metrics["kl"], 0) {
		t.Fatalf("metrics kl tidak finite: %v", metrics)
	}
}

func TestPPOAdaptiveKLIncreasesCoef(t *testing.T) {
	rig := newPPORig(t, 0.5)
	samples := []PPOSample{{PromptIDs: []int64{0}, ResponseIDs: []int64{2}, Reward: 2.0}}
	if _, err := rig.trainer.Train(context.Background(), samples); err != nil {
		t.Fatalf("Train: %v", err)
	}
	metrics := rig.trainer.Metrics()
	if !(metrics["kl_coef"] > 0.1) {
		t.Fatalf("kl_coef = %g, want naik dari beta awal 0.1 (KL terukur > 1.5x target)", metrics["kl_coef"])
	}
	if !(metrics["kl"] > 0) {
		t.Fatalf("metrics kl = %g, want positif", metrics["kl"])
	}
}

// rewardFakeBase adalah base model reward: output = tokenPertama * param.
type rewardFakeBase struct {
	*sftTestModule
	tape *autograd.Tape
}

func (m *rewardFakeBase) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	inputValue, err := input.Value()
	if err != nil {
		return nil, err
	}
	ids, err := tensor.Read[int64](inputValue)
	_ = inputValue.Close()
	if err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, errs.ErrInvalidState
	}
	constTensor, err := tensor.From([]float32{float32(ids[0])}, int64(1), int64(1))
	if err != nil {
		return nil, err
	}
	constVar, err := m.tape.NewVariable(constTensor, false)
	_ = constTensor.Close()
	if err != nil {
		return nil, err
	}
	paramVar, err := ctx.Variable(m.weight)
	if err != nil {
		return nil, err
	}
	return m.tape.Mul(paramVar, constVar)
}
