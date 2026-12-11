package training

import (
	"testing"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

const fuzzTrainingCheckpointMaxBytes = 4096

func fuzzTrainingCheckpointSeed() []byte {
	module, err := nn.NewModule("fuzz-checkpoint")
	if err != nil {
		panic(err)
	}
	weight, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	bias, err := tensor.From[float32]([]float32{0, 0}, 2)
	if err != nil {
		panic(err)
	}
	weightParam, err := nn.NewParameter("weight", weight, true)
	if err != nil {
		panic(err)
	}
	biasParam, err := nn.NewParameter("bias", bias, true)
	if err != nil {
		panic(err)
	}
	if err := module.RegisterParameter("weight", weightParam); err != nil {
		panic(err)
	}
	if err := module.RegisterParameter("bias", biasParam); err != nil {
		panic(err)
	}
	model, err := nn.StateDictOf(module)
	if err != nil {
		panic(err)
	}
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		panic(err)
	}
	state, err := optimizer.MarshalState(optim.Parameters(module))
	if err != nil {
		panic(err)
	}
	checkpoint := NewCheckpoint(5, 100, 0.01, 42, model)
	checkpoint.Optimizer = state
	checkpoint.WithMetadata("notes", "fuzz")
	data, err := checkpoint.MarshalBinary()
	if err != nil {
		panic(err)
	}
	return data
}

func FuzzTrainingCheckpointUnmarshalBinary(f *testing.F) {
	f.Add(fuzzTrainingCheckpointSeed())
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if int64(len(data)) > fuzzTrainingCheckpointMaxBytes {
			return
		}
		var decoded Checkpoint
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		if decoded.Version < minCheckpointVersion || decoded.Version > checkpointVersion {
			t.Fatalf("checkpoint version %d tidak didukung", decoded.Version)
		}
		if decoded.Epoch < 0 || decoded.Step < 0 {
			t.Fatalf("checkpoint epoch/step negatif: epoch=%d step=%d", decoded.Epoch, decoded.Step)
		}
		if decoded.Model == nil || decoded.Optimizer == nil {
			t.Fatal("checkpoint valid membutuhkan model dan optimizer state")
		}
	})
}
