package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func loadPlan(checkpointDir string) (*interop.HuggingFacePlan, error) {
	config, err := interop.ReadHuggingFaceConfigFile(filepath.Join(checkpointDir, "config.json"), interop.DefaultHuggingFaceLimits())
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	var generation *interop.HuggingFaceGenerationMetadata
	generationPath := filepath.Join(checkpointDir, "generation_config.json")
	if _, err := os.Stat(generationPath); err == nil {
		generation, err = interop.ReadHuggingFaceGenerationFile(generationPath, interop.DefaultHuggingFaceLimits())
		if err != nil {
			return nil, fmt.Errorf("read generation config: %w", err)
		}
	}
	plan, err := interop.ResolveHuggingFacePlan(config, generation)
	if err != nil {
		return nil, fmt.Errorf("resolve plan: %w", err)
	}
	return plan, nil
}

// firstRecordFields membaca record pertama dataset JSONL untuk prompt
// inference setelah reload.
func firstRecordFields(ctx context.Context, datasetPath string) (string, string, error) {
	source, err := data.NewJSONLSource(datasetPath)
	if err != nil {
		return "", "", fmt.Errorf("open dataset: %w", err)
	}
	defer func() { _ = source.Close() }()
	sample, err := source.Next(ctx)
	if err != nil {
		return "", "", fmt.Errorf("read first dataset record: %w", err)
	}
	instructionValue, _ := sample.Value("instruction")
	instruction, ok := instructionValue.(string)
	if !ok || instruction == "" {
		return "", "", fmt.Errorf("%w: first dataset record has no string instruction", errs.ErrInvalidArgument)
	}
	input := ""
	if inputValue, present := sample.Value("input"); present && inputValue != nil {
		inputText, ok := inputValue.(string)
		if !ok {
			return "", "", fmt.Errorf("%w: first dataset record input is not string", errs.ErrInvalidArgument)
		}
		input = inputText
	}
	return instruction, input, nil
}

func greedyContinue(ctx context.Context, model *transformer.DecoderOnlyModel, tokenizer data.Tokenizer, tmpl data.ChatTemplate, instruction, input, eosToken string) (string, error) {
	userContent := instruction
	if input != "" {
		userContent += "\n" + input
	}
	promptText, err := tmpl.Render([]data.ChatMessage{{Role: "user", Content: userContent}})
	if err != nil {
		return "", err
	}
	enc, err := tokenizer.Encode(ctx, promptText)
	if err != nil {
		return "", err
	}
	ids := append([]int64(nil), enc.IDs()...)
	eosID, hasEOS := tokenizer.SpecialTokens()[eosToken]
	generated := make([]int64, 0, 8)
	tape := autograd.NewTape()
	defer tape.Close()
	if err := nn.RegisterOperations(tape); err != nil {
		return "", err
	}
	for step := 0; step < 8; step++ {
		nnCtx, err := nn.NewContext(tape)
		if err != nil {
			return "", err
		}
		inputTensor, err := tensor.From[int64](ids, 1, int64(len(ids)))
		if err != nil {
			return "", err
		}
		inputVar, err := tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			return "", err
		}
		logitsVar, err := model.Forward(nnCtx, inputVar, nil)
		if err != nil {
			return "", err
		}
		logitsTensor, err := logitsVar.Value()
		if err != nil {
			return "", err
		}
		metadata, err := logitsTensor.Metadata()
		if err != nil {
			_ = logitsTensor.Close()
			return "", err
		}
		dims := metadata.Shape().Dims()
		values, err := tensor.Read[float32](logitsTensor)
		_ = logitsTensor.Close()
		if err != nil {
			return "", err
		}
		if len(dims) != 3 || len(values) == 0 {
			return "", fmt.Errorf("%w: unexpected logits shape %v", errs.ErrInvalidState, dims)
		}
		vocab := int(dims[2])
		lastRow := values[len(values)-vocab:]
		best := int64(0)
		for i, v := range lastRow {
			if v > lastRow[best] {
				best = int64(i)
			}
		}
		generated = append(generated, best)
		ids = append(ids, best)
		if hasEOS && best == eosID {
			break
		}
	}
	decoded, err := tokenizer.Decode(ctx, generated)
	if err != nil {
		return "", err
	}
	return decoded, nil
}
