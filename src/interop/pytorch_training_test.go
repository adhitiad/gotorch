package interop

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

func makeTrainingParam(t *testing.T, name string, values ...float64) optim.Param {
	t.Helper()
	value, err := tensor.NewTensor(dtype.Float64, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.NewTensor(%q): %v", name, err)
	}
	if err := tensor.Write(value, values); err != nil {
		t.Fatalf("tensor.Write(%q): %v", name, err)
	}
	parameter, err := nn.NewParameter(name, value, true)
	if err != nil {
		t.Fatalf("nn.NewParameter(%q): %v", name, err)
	}
	if err := value.Close(); err != nil {
		t.Fatalf("close tensor %q: %v", name, err)
	}
	return optim.Param{Name: name, Parameter: parameter}
}

func trainingParamValues(t *testing.T, parameter optim.Param) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](parameter.Parameter.Value())
	if err != nil {
		t.Fatalf("tensor.Read(%q): %v", parameter.Name, err)
	}
	return values
}

func applyTrainingGradients(t *testing.T, ctx *nn.Context, parameters []optim.Param, gradients map[string][]float64) {
	t.Helper()
	for _, parameter := range parameters {
		gradient := gradients[parameter.Name]
		if len(gradient) == 0 {
			continue
		}
		factor, err := tensor.NewTensor(dtype.Float64, int64(len(gradient)))
		if err != nil {
			t.Fatalf("gradient tensor %q: %v", parameter.Name, err)
		}
		if err := tensor.Write(factor, gradient); err != nil {
			t.Fatalf("write gradient %q: %v", parameter.Name, err)
		}
		factorVariable, err := ctx.Tape.NewVariable(factor, false)
		if err != nil {
			t.Fatalf("gradient variable %q: %v", parameter.Name, err)
		}
		parameterVariable, err := ctx.Variable(parameter.Parameter)
		if err != nil {
			t.Fatalf("parameter variable %q: %v", parameter.Name, err)
		}
		product, err := ctx.Tape.Mul(parameterVariable, factorVariable)
		if err != nil {
			t.Fatalf("gradient product %q: %v", parameter.Name, err)
		}
		if err := ctx.Tape.Backward(context.Background(), product); err != nil {
			t.Fatalf("gradient backward %q: %v", parameter.Name, err)
		}
		if err := factor.Close(); err != nil {
			t.Fatalf("close gradient %q: %v", parameter.Name, err)
		}
	}
}

func stepConvertedOptimizer(t *testing.T, optimizer optim.Optimizer, parameters []optim.Param, gradients map[string][]float64) {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatalf("nn.NewTape: %v", err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}
	applyTrainingGradients(t, ctx, parameters, gradients)
	if err := optimizer.Step(ctx, parameters); err != nil {
		t.Fatalf("optimizer.Step: %v", err)
	}
}

func validPyTorchSGDState() PyTorchSGDState {
	return PyTorchSGDState{
		LearningRate: 0.05,
		Momentum:     0.9,
		WeightDecay:  0.01,
		Velocities:   map[string][]float64{"weight": {0.2, -0.1}},
	}
}

func validPyTorchAdamState() PyTorchAdamState {
	return PyTorchAdamState{
		LearningRate: 0.01,
		Beta1:        0.9,
		Beta2:        0.999,
		Epsilon:      1e-8,
		WeightDecay:  0.01,
		Steps:        map[string]int64{"weight": 3},
		ExpAvg:       map[string][]float64{"weight": {0.02, -0.01}},
		ExpAvgSq:     map[string][]float64{"weight": {0.0004, 0.0001}},
	}
}

// TestT115SGDFromPyTorchStateMatchesReferenceStep memverifikasi satu langkah
// SGD non-Nesterov terhadap formula referensi PyTorch dengan velocity awal.
func TestT115SGDFromPyTorchStateMatchesReferenceStep(t *testing.T) {
	parameter := makeTrainingParam(t, "weight", 1, -2)
	defer parameter.Parameter.Close()
	parameters := []optim.Param{parameter}
	optimizer, encoded, err := NewSGDFromPyTorchState(validPyTorchSGDState(), parameters)
	if err != nil {
		t.Fatalf("NewSGDFromPyTorchState: %v", err)
	}
	defer optimizer.Close()
	if len(encoded) == 0 {
		t.Fatal("converted SGD state is empty")
	}

	// Byte native harus dapat dimuat oleh optimizer baru pada parameter yang sama.
	restored, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05, Momentum: 0.9, WeightDecay: 0.01})
	if err != nil {
		t.Fatalf("NewSGD restored: %v", err)
	}
	defer restored.Close()
	if err := restored.UnmarshalState(parameters, encoded); err != nil {
		t.Fatalf("UnmarshalState(converted SGD): %v", err)
	}

	stepConvertedOptimizer(t, optimizer, parameters, map[string][]float64{"weight": {0.5, 0.25}})
	// d = grad + wd*w = [0.51, 0.23]
	// v' = 0.9*[0.2,-0.1]+d = [0.69, 0.14]
	// w' = w - 0.05*v' = [0.9655, -2.007]
	assertCloseSlice(t, trainingParamValues(t, parameter), []float64{0.9655, -2.007}, 1e-12, 1e-12, "converted SGD step")
}

func referenceAdamStep(weight, grad, expAvg, expAvgSq []float64, priorStep int64, cfg PyTorchAdamState) []float64 {
	nextStep := float64(priorStep + 1)
	biasCorrection1 := 1 - math.Pow(cfg.Beta1, nextStep)
	biasCorrection2 := 1 - math.Pow(cfg.Beta2, nextStep)
	want := make([]float64, len(weight))
	for i := range weight {
		effectiveGrad := grad[i]
		if !cfg.AdamW {
			effectiveGrad += cfg.WeightDecay * weight[i]
		}
		m := cfg.Beta1*expAvg[i] + (1-cfg.Beta1)*effectiveGrad
		v := cfg.Beta2*expAvgSq[i] + (1-cfg.Beta2)*effectiveGrad*effectiveGrad
		update := (m / biasCorrection1) / (math.Sqrt(v/biasCorrection2) + cfg.Epsilon)
		if cfg.AdamW {
			update += cfg.WeightDecay * weight[i]
		}
		want[i] = weight[i] - cfg.LearningRate*update
	}
	return want
}

// TestT115AdamFromPyTorchStateMatchesReferenceStep memverifikasi koreksi bias
// memakai step PyTorch yang dimigrasi, bukan step yang mulai dari nol.
func TestT115AdamFromPyTorchStateMatchesReferenceStep(t *testing.T) {
	for _, adamW := range []bool{false, true} {
		name := "adam_coupled"
		if adamW {
			name = "adamw_decoupled"
		}
		t.Run(name, func(t *testing.T) {
			parameter := makeTrainingParam(t, "weight", 1, -2)
			defer parameter.Parameter.Close()
			parameters := []optim.Param{parameter}
			state := validPyTorchAdamState()
			state.AdamW = adamW

			optimizer, _, err := NewAdamFromPyTorchState(state, parameters)
			if err != nil {
				t.Fatalf("NewAdamFromPyTorchState: %v", err)
			}
			defer optimizer.Close()

			gradients := []float64{0.2, -0.1}
			want := referenceAdamStep([]float64{1, -2}, gradients, state.ExpAvg["weight"], state.ExpAvgSq["weight"], state.Steps["weight"], state)
			stepConvertedOptimizer(t, optimizer, parameters, map[string][]float64{"weight": gradients})
			assertCloseSlice(t, trainingParamValues(t, parameter), want, 1e-12, 1e-12, name)
		})
	}
}

func TestT115OptimizerConversionRejectsUnsupportedVariants(t *testing.T) {
	parameter := makeTrainingParam(t, "weight", 1, 2)
	defer parameter.Parameter.Close()
	parameters := []optim.Param{parameter}

	sgdCases := []struct {
		name   string
		mutate func(*PyTorchSGDState)
		want   error
	}{
		{"dampening", func(s *PyTorchSGDState) { s.Dampening = 0.1 }, errs.ErrUnsupportedOperation},
		{"nesterov", func(s *PyTorchSGDState) { s.Nesterov = true }, errs.ErrUnsupportedOperation},
		{"maximize", func(s *PyTorchSGDState) { s.Maximize = true }, errs.ErrUnsupportedOperation},
		{"missing velocity", func(s *PyTorchSGDState) { s.Velocities = map[string][]float64{} }, errs.ErrInvalidArgument},
		{"unknown velocity", func(s *PyTorchSGDState) { s.Velocities["other"] = []float64{1, 2} }, errs.ErrInvalidArgument},
		{"wrong velocity length", func(s *PyTorchSGDState) { s.Velocities["weight"] = []float64{1} }, errs.ErrInvalidArgument},
		{"non-finite velocity", func(s *PyTorchSGDState) { s.Velocities["weight"] = []float64{math.NaN(), 0} }, errs.ErrInvalidArgument},
		{"velocity without momentum", func(s *PyTorchSGDState) { s.Momentum = 0 }, errs.ErrInvalidArgument},
	}
	for _, tc := range sgdCases {
		t.Run("sgd/"+tc.name, func(t *testing.T) {
			state := validPyTorchSGDState()
			tc.mutate(&state)
			optimizer, _, err := NewSGDFromPyTorchState(state, parameters)
			if optimizer != nil {
				optimizer.Close()
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("filtered SGD error = %v, want %v", err, tc.want)
			}
		})
	}

	adamCases := []struct {
		name   string
		mutate func(*PyTorchAdamState)
		want   error
	}{
		{"amsgrad", func(s *PyTorchAdamState) { s.AMSGrad = true }, errs.ErrUnsupportedOperation},
		{"maximize", func(s *PyTorchAdamState) { s.Maximize = true }, errs.ErrUnsupportedOperation},
		{"beta1 zero", func(s *PyTorchAdamState) { s.Beta1 = 0 }, errs.ErrInvalidArgument},
		{"epsilon zero", func(s *PyTorchAdamState) { s.Epsilon = 0 }, errs.ErrInvalidArgument},
		{"negative step", func(s *PyTorchAdamState) { s.Steps["weight"] = -1 }, errs.ErrInvalidArgument},
		{"missing exp_avg_sq", func(s *PyTorchAdamState) { s.ExpAvgSq = map[string][]float64{} }, errs.ErrInvalidArgument},
		{"negative exp_avg_sq", func(s *PyTorchAdamState) { s.ExpAvgSq["weight"] = []float64{-1, 0} }, errs.ErrInvalidArgument},
		{"non-finite exp_avg", func(s *PyTorchAdamState) { s.ExpAvg["weight"] = []float64{math.Inf(1), 0} }, errs.ErrInvalidArgument},
		{"wrong moment length", func(s *PyTorchAdamState) { s.ExpAvg["weight"] = []float64{1} }, errs.ErrInvalidArgument},
	}
	for _, tc := range adamCases {
		t.Run("adam/"+tc.name, func(t *testing.T) {
			state := validPyTorchAdamState()
			tc.mutate(&state)
			optimizer, _, err := NewAdamFromPyTorchState(state, parameters)
			if optimizer != nil {
				optimizer.Close()
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("filtered Adam error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestT115OptimizerSupportMatrix(t *testing.T) {
	matrix := PyTorchOptimizerSupportMatrix()
	if len(matrix) == 0 {
		t.Fatal("optimizer support matrix is empty")
	}
	seen := make(map[string]SupportStatus, len(matrix))
	for _, entry := range matrix {
		if entry.Optimizer == "" || entry.Notes == "" {
			t.Fatalf("incomplete support entry: %+v", entry)
		}
		if err := entry.Status.Validate(); err != nil {
			t.Fatalf("support entry %q: %v", entry.Optimizer, err)
		}
		seen[entry.Optimizer] = entry.Status
	}
	if seen["sgd"] != StatusExperimental || seen["adam"] != StatusExperimental || seen["adamw"] != StatusExperimental {
		t.Fatalf("supported optimizer rows = %v", seen)
	}
	if seen["sgd_nesterov"] != StatusUnsupported || seen["adam_amsgrad"] != StatusUnsupported {
		t.Fatalf("unsupported optimizer rows = %v", seen)
	}
}

func TestT115SchedulerFromPyTorchStateMatchesReferenceSteps(t *testing.T) {
	cases := []struct {
		name  string
		state PyTorchSchedulerState
		next  float64
	}{
		{name: "constant", state: PyTorchSchedulerState{Kind: PyTorchSchedulerConstant, BaseLearningRate: 0.1, Step: 10, CurrentLearningRate: 0.1}, next: 0.1},
		{name: "exponential", state: PyTorchSchedulerState{Kind: PyTorchSchedulerExponential, BaseLearningRate: 0.1, Step: 3, CurrentLearningRate: 0.0729, Gamma: 0.9}, next: 0.06561},
		{name: "step_lr", state: PyTorchSchedulerState{Kind: PyTorchSchedulerStepLR, BaseLearningRate: 0.1, Step: 5, CurrentLearningRate: 0.025, Gamma: 0.5, StepSize: 2}, next: 0.0125},
		{name: "linear", state: PyTorchSchedulerState{Kind: PyTorchSchedulerLinear, BaseLearningRate: 0.1, Step: 5, CurrentLearningRate: 0.06, EndLearningRate: 0.02, TotalSteps: 10}, next: 0.052},
		{name: "cosine", state: PyTorchSchedulerState{Kind: PyTorchSchedulerCosine, BaseLearningRate: 0.1, Step: 5, CurrentLearningRate: 0.055, MinimumLearningRate: 0.01, TotalSteps: 10}, next: 0.04109423525317737},
		{name: "warmup", state: PyTorchSchedulerState{Kind: PyTorchSchedulerWarmup, BaseLearningRate: 0.1, Step: 2, CurrentLearningRate: 0.046, StartLearningRate: 0.01, WarmupSteps: 5}, next: 0.064},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			scheduler, encoded, err := NewSchedulerFromPyTorchState(tc.state)
			if err != nil {
				t.Fatalf("NewSchedulerFromPyTorchState: %v", err)
			}
			decoded, err := optim.DecodeSchedulerState(encoded)
			if err != nil {
				t.Fatalf("DecodeSchedulerState: %v", err)
			}
			if decoded.Step != tc.state.Step || decoded.BaseLearningRate != tc.state.BaseLearningRate {
				t.Fatalf("decoded scheduler = %+v", decoded)
			}
			if !toleranceClose(1e-12, 1e-12, decoded.CurrentLearningRate, tc.state.CurrentLearningRate) {
				t.Fatalf("decoded current LR = %g, want %g", decoded.CurrentLearningRate, tc.state.CurrentLearningRate)
			}
			if !toleranceClose(1e-12, 1e-12, scheduler.LastLearningRate(), tc.state.CurrentLearningRate) {
				t.Fatalf("restored LastLearningRate = %g", scheduler.LastLearningRate())
			}

			dummy, err := optim.NewSGD(optim.SGDConfig{LearningRate: tc.state.CurrentLearningRate})
			if err != nil {
				t.Fatalf("dummy optimizer: %v", err)
			}
			defer dummy.Close()
			if err := scheduler.Step(dummy); err != nil {
				t.Fatalf("scheduler.Step: %v", err)
			}
			if !toleranceClose(1e-12, 1e-12, dummy.LearningRate(), tc.next) {
				t.Fatalf("next dummy LR = %g, want %g", dummy.LearningRate(), tc.next)
			}
			if !toleranceClose(1e-12, 1e-12, scheduler.LastLearningRate(), tc.next) {
				t.Fatalf("next scheduler LR = %g, want %g", scheduler.LastLearningRate(), tc.next)
			}
		})
	}
}

func TestT115SchedulerConversionRejectsUnsupportedAndMismatchedState(t *testing.T) {
	cases := []struct {
		name  string
		state PyTorchSchedulerState
		want  error
	}{
		{name: "reduce on plateau", state: PyTorchSchedulerState{Kind: "reduce_on_plateau", BaseLearningRate: 0.1, CurrentLearningRate: 0.1}, want: errs.ErrUnsupportedOperation},
		{name: "one cycle", state: PyTorchSchedulerState{Kind: "one_cycle", BaseLearningRate: 0.1, CurrentLearningRate: 0.1}, want: errs.ErrUnsupportedOperation},
		{name: "current mismatch", state: PyTorchSchedulerState{Kind: PyTorchSchedulerExponential, BaseLearningRate: 0.1, Step: 3, CurrentLearningRate: 0.07, Gamma: 0.9}, want: errs.ErrInvalidState},
		{name: "negative step", state: PyTorchSchedulerState{Kind: PyTorchSchedulerConstant, BaseLearningRate: 0.1, Step: -1, CurrentLearningRate: 0.1}, want: errs.ErrInvalidArgument},
		{name: "invalid gamma", state: PyTorchSchedulerState{Kind: PyTorchSchedulerExponential, BaseLearningRate: 0.1, Step: 1, CurrentLearningRate: 0.1, Gamma: 1}, want: errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, _, err := NewSchedulerFromPyTorchState(tc.state); !errors.Is(err, tc.want) {
				t.Fatalf("scheduler conversion error = %v, want %v", err, tc.want)
			}
		})
	}
}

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
