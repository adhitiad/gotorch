package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

func TestT115TrainingCheckpointFromConvertedStates(t *testing.T) {
	parameter := makeTrainingParam(t, "weight", 1, -2)
	defer parameter.Parameter.Close()
	parameters := []optim.Param{parameter}

	model := nn.NewStateDict()
	defer model.Close()
	weight := mustTensor(t, []float64{1, -2}, 2)
	defer weight.Close()
	if err := model.Put("weight", weight); err != nil {
		t.Fatalf("model.Put: %v", err)
	}

	sgd := PyTorchSGDState{
		LearningRate: 0.0729,
		Momentum:     0.9,
		WeightDecay:  0.01,
		Velocities:   map[string][]float64{"weight": {0.2, -0.1}},
	}
	scheduler := PyTorchSchedulerState{
		Kind: PyTorchSchedulerExponential, BaseLearningRate: 0.1, Step: 3, CurrentLearningRate: 0.0729, Gamma: 0.9,
	}
	checkpoint, err := NewTrainingCheckpointFromPyTorchStates(PyTorchTrainingCheckpointInput{
		Model: model, Parameters: parameters, SGD: &sgd, Scheduler: &scheduler,
		Epoch: 2, Step: 40, LearningRate: 0.0729, RNGSeed: 42, RNGDrawCount: 7,
		Metadata: map[string]string{"source": "pytorch_sanitized"},
	})
	if err != nil {
		t.Fatalf("NewTrainingCheckpointFromPyTorchStates: %v", err)
	}
	if checkpoint.RNGSeed != 42 || checkpoint.RNGDrawCount != 7 || checkpoint.SchedulerStep != 3 {
		t.Fatalf("checkpoint fields = seed %d draws %d scheduler step %d", checkpoint.RNGSeed, checkpoint.RNGDrawCount, checkpoint.SchedulerStep)
	}
	if !toleranceClose(1e-12, 1e-12, checkpoint.SchedulerLR, 0.0729) {
		t.Fatalf("checkpoint scheduler LR = %g", checkpoint.SchedulerLR)
	}

	restoredOptimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.0729, Momentum: 0.9, WeightDecay: 0.01})
	if err != nil {
		t.Fatalf("restored optimizer: %v", err)
	}
	defer restoredOptimizer.Close()
	if err := restoredOptimizer.UnmarshalState(parameters, checkpoint.Optimizer); err != nil {
		t.Fatalf("checkpoint optimizer state does not unmarshal: %v", err)
	}

	data, err := checkpoint.MarshalBinary()
	if err != nil {
		t.Fatalf("checkpoint.MarshalBinary: %v", err)
	}
	decodedCheckpoint := new(training.Checkpoint)
	if err := decodedCheckpoint.UnmarshalBinary(data); err != nil {
		t.Fatalf("checkpoint.UnmarshalBinary: %v", err)
	}
	defer func() {
		if decodedCheckpoint.Model != nil {
			_ = decodedCheckpoint.Model.Close()
		}
	}()
	if string(decodedCheckpoint.Optimizer) != string(checkpoint.Optimizer) {
		t.Fatal("checkpoint optimizer bytes changed across round trip")
	}
	if string(decodedCheckpoint.SchedulerState) != string(checkpoint.SchedulerState) {
		t.Fatal("checkpoint scheduler bytes changed across round trip")
	}
}

func TestT115TrainingCheckpointRejectsAmbiguousOptimizerAndLRMismatch(t *testing.T) {
	parameter := makeTrainingParam(t, "weight", 1, 2)
	defer parameter.Parameter.Close()
	model := nn.NewStateDict()
	defer model.Close()
	weight := mustTensor(t, []float64{1, 2}, 2)
	defer weight.Close()
	if err := model.Put("weight", weight); err != nil {
		t.Fatalf("model.Put: %v", err)
	}
	sgd := validPyTorchSGDState()
	adam := validPyTorchAdamState()
	scheduler := PyTorchSchedulerState{Kind: PyTorchSchedulerConstant, BaseLearningRate: 0.1, CurrentLearningRate: 0.1}

	if _, err := NewTrainingCheckpointFromPyTorchStates(PyTorchTrainingCheckpointInput{
		Model: model, Parameters: []optim.Param{parameter}, SGD: &sgd, Adam: &adam, LearningRate: 0.05,
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("both optimizers error = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewTrainingCheckpointFromPyTorchStates(PyTorchTrainingCheckpointInput{
		Model: model, Parameters: []optim.Param{parameter}, SGD: &sgd, Scheduler: &scheduler, LearningRate: 0.05,
	}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("scheduler LR mismatch error = %v, want ErrInvalidState", err)
	}
}
