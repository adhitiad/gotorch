package interop

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

// PyTorchSchedulerKind mengidentifikasi satu scheduler yang dapat dipetakan
// ke konstruktor scheduler bawaan GoTorch.
type PyTorchSchedulerKind string

const (
	PyTorchSchedulerConstant    PyTorchSchedulerKind = "constant"
	PyTorchSchedulerExponential PyTorchSchedulerKind = "exponential"
	PyTorchSchedulerStepLR      PyTorchSchedulerKind = "step_lr"
	PyTorchSchedulerLinear      PyTorchSchedulerKind = "linear"
	PyTorchSchedulerCosine      PyTorchSchedulerKind = "cosine"
	PyTorchSchedulerWarmup      PyTorchSchedulerKind = "warmup"
)

// String mengembalikan nama kanonik jenis scheduler.
func (k PyTorchSchedulerKind) String() string { return string(k) }

// Validate memeriksa apakah jenis scheduler dikenal.
func (k PyTorchSchedulerKind) Validate() error {
	switch k {
	case PyTorchSchedulerConstant, PyTorchSchedulerExponential, PyTorchSchedulerStepLR,
		PyTorchSchedulerLinear, PyTorchSchedulerCosine, PyTorchSchedulerWarmup:
		return nil
	default:
		return fmt.Errorf("%w: unsupported PyTorch scheduler kind %q", errs.ErrUnsupportedOperation, k)
	}
}

// PyTorchSchedulerState adalah representasi scheduler hasil sanitasi dari
// converter terpercaya. CurrentLearningRate adalah learning rate setelah
// Step yang dicatat Step; nilainya harus cocok dengan formula scheduler
// pada langkah tersebut.
type PyTorchSchedulerState struct {
	Kind                PyTorchSchedulerKind `json:"kind"`
	BaseLearningRate    float64              `json:"base_learning_rate"`
	Step                int64                `json:"step"`
	CurrentLearningRate float64              `json:"current_learning_rate"`
	Gamma               float64              `json:"gamma,omitempty"`
	StepSize            int64                `json:"step_size,omitempty"`
	EndLearningRate     float64              `json:"end_learning_rate,omitempty"`
	TotalSteps          int64                `json:"total_steps,omitempty"`
	MinimumLearningRate float64              `json:"minimum_learning_rate,omitempty"`
	WarmupSteps         int64                `json:"warmup_steps,omitempty"`
	StartLearningRate   float64              `json:"start_learning_rate,omitempty"`
}

// Validate memeriksa field scheduler untuk jenis yang dinyatakan dan
// mencocokkan CurrentLearningRate dengan formula pada Step.
func (s PyTorchSchedulerState) Validate() error {
	if err := s.Kind.Validate(); err != nil {
		return err
	}
	if err := validateFiniteFloat("scheduler base learning rate", s.BaseLearningRate); err != nil {
		return err
	}
	if err := validateFiniteFloat("scheduler current learning rate", s.CurrentLearningRate); err != nil {
		return err
	}
	if s.BaseLearningRate <= 0 {
		return fmt.Errorf("%w: scheduler base learning rate must be positive", errs.ErrInvalidArgument)
	}
	if s.CurrentLearningRate < 0 {
		return fmt.Errorf("%w: scheduler current learning rate must be non-negative", errs.ErrInvalidArgument)
	}
	if s.Step < 0 {
		return fmt.Errorf("%w: scheduler step must be non-negative", errs.ErrInvalidArgument)
	}
	if err := validateSchedulerKindFields(s); err != nil {
		return err
	}
	expected, err := s.expectedCurrentLearningRate()
	if err != nil {
		return err
	}
	if !learningRatesClose(expected, s.CurrentLearningRate) {
		return fmt.Errorf("%w: scheduler current learning rate %g does not match %s schedule at step %d (want %g)", errs.ErrInvalidState, s.CurrentLearningRate, s.Kind, s.Step, expected)
	}
	return nil
}

func validateSchedulerKindFields(s PyTorchSchedulerState) error {
	switch s.Kind {
	case PyTorchSchedulerConstant:
		return nil
	case PyTorchSchedulerExponential:
		return validateGamma("exponential", s.Gamma, true)
	case PyTorchSchedulerStepLR:
		if s.StepSize <= 0 {
			return fmt.Errorf("%w: step_lr step_size must be positive", errs.ErrInvalidArgument)
		}
		return validateGamma("step_lr", s.Gamma, true)
	case PyTorchSchedulerLinear:
		if err := validateFiniteFloat("linear end learning rate", s.EndLearningRate); err != nil {
			return err
		}
		if s.TotalSteps <= 0 {
			return fmt.Errorf("%w: linear total_steps must be positive", errs.ErrInvalidArgument)
		}
		if s.EndLearningRate < 0 || s.EndLearningRate > s.BaseLearningRate {
			return fmt.Errorf("%w: linear end learning rate is outside [0,base]", errs.ErrInvalidArgument)
		}
	case PyTorchSchedulerCosine:
		if err := validateFiniteFloat("cosine minimum learning rate", s.MinimumLearningRate); err != nil {
			return err
		}
		if s.TotalSteps <= 0 {
			return fmt.Errorf("%w: cosine total_steps must be positive", errs.ErrInvalidArgument)
		}
		if s.MinimumLearningRate < 0 || s.MinimumLearningRate > s.BaseLearningRate {
			return fmt.Errorf("%w: cosine minimum learning rate is outside [0,base]", errs.ErrInvalidArgument)
		}
	case PyTorchSchedulerWarmup:
		if err := validateFiniteFloat("warmup start learning rate", s.StartLearningRate); err != nil {
			return err
		}
		if s.WarmupSteps <= 0 {
			return fmt.Errorf("%w: warmup warmup_steps must be positive", errs.ErrInvalidArgument)
		}
		if s.StartLearningRate < 0 || s.StartLearningRate > s.BaseLearningRate {
			return fmt.Errorf("%w: warmup start learning rate is outside [0,base]", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateGamma(kind string, gamma float64, requireDecay bool) error {
	if err := validateFiniteFloat(kind+" gamma", gamma); err != nil {
		return err
	}
	if gamma <= 0 || gamma >= 1 {
		return fmt.Errorf("%w: %s gamma %g is outside (0,1)", errs.ErrInvalidArgument, kind, gamma)
	}
	return nil
}

func (s PyTorchSchedulerState) expectedCurrentLearningRate() (float64, error) {
	var value float64
	switch s.Kind {
	case PyTorchSchedulerConstant:
		value = s.BaseLearningRate
	case PyTorchSchedulerExponential:
		value = s.BaseLearningRate * math.Pow(s.Gamma, float64(s.Step))
	case PyTorchSchedulerStepLR:
		value = s.BaseLearningRate * math.Pow(s.Gamma, math.Floor(float64(s.Step)/float64(s.StepSize)))
	case PyTorchSchedulerLinear:
		fraction := float64(s.Step) / float64(s.TotalSteps)
		if fraction > 1 {
			fraction = 1
		}
		value = s.BaseLearningRate + (s.EndLearningRate-s.BaseLearningRate)*fraction
	case PyTorchSchedulerCosine:
		fraction := float64(s.Step) / float64(s.TotalSteps)
		if fraction > 1 {
			fraction = 1
		}
		value = s.MinimumLearningRate + 0.5*(s.BaseLearningRate-s.MinimumLearningRate)*(1+math.Cos(math.Pi*fraction))
	case PyTorchSchedulerWarmup:
		if s.Step >= s.WarmupSteps {
			value = s.BaseLearningRate
		} else {
			fraction := float64(s.Step) / float64(s.WarmupSteps)
			value = s.StartLearningRate + (s.BaseLearningRate-s.StartLearningRate)*fraction
		}
	default:
		return 0, fmt.Errorf("%w: unsupported PyTorch scheduler kind %q", errs.ErrUnsupportedOperation, s.Kind)
	}
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		return 0, fmt.Errorf("%w: scheduler schedule produced invalid learning rate %g", errs.ErrInvalidState, value)
	}
	return value, nil
}

func learningRatesClose(left, right float64) bool {
	difference := math.Abs(left - right)
	return difference <= 1e-12+1e-9*math.Max(math.Abs(left), math.Abs(right))
}

// PyTorchSchedulerSupportDefinition mendokumentasikan subset scheduler yang
// didukung untuk migrasi state.
type PyTorchSchedulerSupportDefinition struct {
	Kind   PyTorchSchedulerKind `json:"kind"`
	Status SupportStatus        `json:"status"`
	Notes  string               `json:"notes"`
}

var pytorchSchedulerSupportMatrix = []PyTorchSchedulerSupportDefinition{
	{Kind: PyTorchSchedulerConstant, Status: StatusExperimental, Notes: "Learning rate tetap pada base rate."},
	{Kind: PyTorchSchedulerExponential, Status: StatusExperimental, Notes: "Base dikali gamma^step."},
	{Kind: PyTorchSchedulerStepLR, Status: StatusExperimental, Notes: "Decay diskret setiap step_size langkah."},
	{Kind: PyTorchSchedulerLinear, Status: StatusExperimental, Notes: "Interpolasi linear dari base ke end selama total_steps."},
	{Kind: PyTorchSchedulerCosine, Status: StatusExperimental, Notes: "Annealing kosinus tanpa restart."},
	{Kind: PyTorchSchedulerWarmup, Status: StatusExperimental, Notes: "Warmup linear dari start ke base selama warmup_steps."},
}

// PyTorchSchedulerSupportMatrix mengembalikan salinan matriks dukungan scheduler.
func PyTorchSchedulerSupportMatrix() []PyTorchSchedulerSupportDefinition {
	result := make([]PyTorchSchedulerSupportDefinition, len(pytorchSchedulerSupportMatrix))
	copy(result, pytorchSchedulerSupportMatrix)
	return result
}

// NewSchedulerFromPyTorchState membuat scheduler GoTorch yang dipulihkan dan
// mengembalikan byte state native versi 1. Jenis scheduler di luar subset
// tertutup ditolak; fungsi ini tidak menerima definisi callable kustom.
func NewSchedulerFromPyTorchState(state PyTorchSchedulerState) (optim.Scheduler, []byte, error) {
	if err := state.Validate(); err != nil {
		return nil, nil, err
	}
	scheduler, err := newGoTorchScheduler(state)
	if err != nil {
		return nil, nil, err
	}
	encoded, err := optim.EncodeSchedulerState(optim.SchedulerState{
		Step:                state.Step,
		BaseLearningRate:    state.BaseLearningRate,
		CurrentLearningRate: state.CurrentLearningRate,
	})
	if err != nil {
		return nil, nil, err
	}
	stateful, ok := scheduler.(optim.StatefulScheduler)
	if !ok {
		return nil, nil, fmt.Errorf("%w: migrated scheduler does not expose state", errs.ErrInvalidState)
	}
	if err := stateful.UnmarshalState(encoded); err != nil {
		return nil, nil, err
	}
	restored, err := stateful.MarshalState()
	if err != nil {
		return nil, nil, err
	}
	return scheduler, restored, nil
}

func newGoTorchScheduler(state PyTorchSchedulerState) (optim.Scheduler, error) {
	switch state.Kind {
	case PyTorchSchedulerConstant:
		return optim.ConstantSchedule(state.BaseLearningRate)
	case PyTorchSchedulerExponential:
		return optim.ExponentialSchedule(state.BaseLearningRate, state.Gamma)
	case PyTorchSchedulerStepLR:
		return optim.StepLR(state.BaseLearningRate, state.StepSize, state.Gamma)
	case PyTorchSchedulerLinear:
		return optim.LinearSchedule(state.BaseLearningRate, state.EndLearningRate, state.TotalSteps)
	case PyTorchSchedulerCosine:
		return optim.CosineSchedule(state.BaseLearningRate, state.MinimumLearningRate, state.TotalSteps)
	case PyTorchSchedulerWarmup:
		return optim.WarmupSchedule(state.StartLearningRate, state.BaseLearningRate, state.WarmupSteps)
	default:
		return nil, fmt.Errorf("%w: unsupported PyTorch scheduler kind %q", errs.ErrUnsupportedOperation, state.Kind)
	}
}
