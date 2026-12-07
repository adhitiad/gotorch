package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

// PyTorchTrainingCheckpointInput menyatukan model weights yang sudah
// tervalidasi dengan satu state optimizer hasil sanitasi, scheduler opsional,
// progres, dan titik RNG GoTorch eksplisit. Tepat satu dari SGD atau Adam
// harus non-nil.
type PyTorchTrainingCheckpointInput struct {
	Model        *nn.StateDict
	Parameters   []optim.Param
	SGD          *PyTorchSGDState
	Adam         *PyTorchAdamState
	Scheduler    *PyTorchSchedulerState
	Epoch        int64
	Step         int64
	LearningRate float64
	RNGSeed      int64
	RNGDrawCount int64
	Metadata     map[string]string
}

// NewTrainingCheckpointFromPyTorchStates mengonversi state pelatihan hasil
// sanitasi ke checkpoint native GoTorch versi terkini. Model state harus
// sudah dihasilkan melalui jalur Safetensors/native yang aman; fungsi ini
// tidak membuka checkpoint PyTorch. Scheduler opsional harus cocok dengan
// LearningRate yang dicatat pada checkpoint.
func NewTrainingCheckpointFromPyTorchStates(input PyTorchTrainingCheckpointInput) (*training.Checkpoint, error) {
	if input.Model == nil {
		return nil, fmt.Errorf("%w: migrated model state is required", errs.ErrInvalidArgument)
	}
	if (input.SGD == nil) == (input.Adam == nil) {
		return nil, fmt.Errorf("%w: exactly one migrated optimizer state is required", errs.ErrInvalidArgument)
	}
	if input.Epoch < 0 || input.Step < 0 || input.RNGDrawCount < 0 {
		return nil, fmt.Errorf("%w: checkpoint progress and RNG draw count must be non-negative", errs.ErrInvalidArgument)
	}
	if err := validateFiniteFloat("checkpoint learning rate", input.LearningRate); err != nil {
		return nil, err
	}
	if input.LearningRate <= 0 || input.LearningRate > 1e30 {
		return nil, fmt.Errorf("%w: checkpoint learning rate %g is out of range", errs.ErrInvalidArgument, input.LearningRate)
	}

	var optimizerState []byte
	var err error
	if input.SGD != nil {
		var sgd *optim.SGD
		sgd, optimizerState, err = NewSGDFromPyTorchState(*input.SGD, input.Parameters)
		if err == nil {
			err = sgd.Close()
		}
	} else {
		var adam *optim.Adam
		adam, optimizerState, err = NewAdamFromPyTorchState(*input.Adam, input.Parameters)
		if err == nil {
			err = adam.Close()
		}
	}
	if err != nil {
		return nil, err
	}

	schedulerStep := int64(0)
	schedulerLR := input.LearningRate
	var schedulerState []byte
	if input.Scheduler != nil {
		_, schedulerState, err = NewSchedulerFromPyTorchState(*input.Scheduler)
		if err != nil {
			return nil, err
		}
		decoded, err := optim.DecodeSchedulerState(schedulerState)
		if err != nil {
			return nil, err
		}
		schedulerStep = decoded.Step
		schedulerLR = decoded.CurrentLearningRate
		if !learningRatesClose(schedulerLR, input.LearningRate) {
			return nil, fmt.Errorf("%w: checkpoint learning rate %g does not match migrated scheduler learning rate %g", errs.ErrInvalidState, input.LearningRate, schedulerLR)
		}
	}

	checkpoint := training.NewCheckpoint(input.Epoch, input.Step, input.LearningRate, input.RNGSeed, input.Model)
	checkpoint.RNGDrawCount = input.RNGDrawCount
	checkpoint.SchedulerStep = schedulerStep
	checkpoint.SchedulerLR = schedulerLR
	checkpoint.Optimizer = append([]byte(nil), optimizerState...)
	if schedulerState != nil {
		checkpoint.WithSchedulerState(schedulerState)
	}
	for name, value := range input.Metadata {
		checkpoint.Metadata[name] = value
	}
	if err := checkpoint.Validate(); err != nil {
		return nil, err
	}
	if _, err := checkpoint.MarshalBinary(); err != nil {
		return nil, fmt.Errorf("marshaled migrated checkpoint: %w", err)
	}
	return checkpoint, nil
}
