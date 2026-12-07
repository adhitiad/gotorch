package inference

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func TestTextGeneratorWithDecoderOnlyModel(t *testing.T) {
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	model, err := transformer.NewDecoderOnlyModel("m", desc, transformer.ModelConfig{
		VocabularySize: 32, HiddenDim: 16, Layers: 1, QueryHeads: 4, KeyValueHeads: 2,
		IntermediateDim: 32, MaxSeqLen: 32, DType: dtype.Float32, RNG: nn.NewRNG(1),
	})
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()

	forward := func(ctx context.Context, inputIDs []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		tape := autograd.NewTape()
		nnctx, err := nn.NewContext(tape)
		if err != nil {
			tape.Close()
			return nil, nil, err
		}
		if err := nn.RegisterOperations(tape); err != nil {
			tape.Close()
			return nil, nil, err
		}
		tok, err := tensor.From(inputIDs, 1, int64(len(inputIDs)))
		if err != nil {
			tape.Close()
			return nil, nil, err
		}
		inp, err := tape.NewVariable(tok, false)
		if err != nil {
			tok.Close()
			tape.Close()
			return nil, nil, err
		}
		out, err := model.Forward(nnctx, inp, nil)
		if err != nil {
			tape.Close()
			return nil, nil, err
		}
		val, err := out.Value()
		if err != nil {
			tape.Close()
			return nil, nil, err
		}
		meta, err := val.Metadata()
		if err != nil {
			val.Close()
			tape.Close()
			return nil, nil, err
		}
		dims := append([]int64(nil), meta.Shape().Dims()...)
		data, err := tensor.Read[float32](val)
		if err != nil {
			val.Close()
			tape.Close()
			return nil, nil, err
		}
		copyTensor, err := tensor.NewTensor(dtype.Float32, dims...)
		if err != nil {
			val.Close()
			tape.Close()
			return nil, nil, err
		}
		if err := tensor.Write(copyTensor, data); err != nil {
			copyTensor.Close()
			val.Close()
			tape.Close()
			return nil, nil, err
		}
		val.Close()
		tape.Close()
		return copyTensor, nil, nil
	}

	gen := &TextGenerator{ForwardFn: forward, Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42}, Limits: TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 12}}
	res, err := gen.Generate(context.Background(), TextRequest{PromptIDs: []int64{1, 2}, MaxNewTokens: 3})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(res.GeneratedIDs) != 3 {
		t.Fatalf("generated=%d want 3", len(res.GeneratedIDs))
	}
}
