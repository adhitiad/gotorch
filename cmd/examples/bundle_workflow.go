package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/app/serving"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

type bundleInferAdapter struct{ g *inference.TextGenerator }

func (a bundleInferAdapter) Infer(ctx context.Context, input any) (any, error) {
	m, ok := input.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("input must be object")
	}
	prompt, _ := m["prompt"].(string)
	res, err := a.g.Generate(ctx, inference.TextRequest{Prompt: prompt, MaxNewTokens: 1})
	if err != nil {
		return nil, err
	}
	return map[string]any{"text": res.Text, "generated_tokens": len(res.GeneratedIDs)}, nil
}

func runBundleWorkflow(out io.Writer) error {
	dir := filepath.Join(os.TempDir(), "gotorch-example-bundle")
	_ = os.RemoveAll(dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	architecture, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		return err
	}
	plan := &interop.HuggingFacePlan{
		Architecture:          architecture,
		DType:                 dtype.Float32,
		VocabularySize:        263,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                1,
		MaxPositionEmbeddings: 64,
		RoPETheta:             10000,
		EOS:                   []int64{1},
		DoSample:              false,
		SamplingConfig:        generation.SamplingConfig{Temperature: 1, RepetitionPenalty: 1, Seed: 42},
		MaxNewTokens:          2,
		NumReturnSequences:    1,
	}
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		return fmt.Errorf("decoder-only descriptor missing")
	}
	model, err := transformer.NewDecoderOnlyModel("bundle", desc, transformer.ModelConfig{
		VocabularySize: 263, HiddenDim: 8, Layers: 1, QueryHeads: 2, KeyValueHeads: 1,
		IntermediateDim: 16, MaxSeqLen: 64, RoPETheta: 10000, DType: dtype.Float32, RNG: nn.NewRNG(1),
	})
	if err != nil {
		return err
	}
	if _, err := interop.ExportDecoderOnlyModel(plan, model, dir, interop.ExportOptions{Revision: "demo-rev"}); err != nil {
		_ = model.Close()
		return err
	}
	exportDir := dir + "-exported"
	_ = os.RemoveAll(exportDir)
	if _, err := interop.ExportDecoderOnlyModel(plan, model, exportDir, interop.ExportOptions{Revision: "demo-rev-exported"}); err != nil {
		_ = model.Close()
		return err
	}
	if err := model.Close(); err != nil {
		return err
	}
	defer os.RemoveAll(exportDir)

	report, err := inspect.Bundle(dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "stage=verify ok=%v arch=%s dtype=%s\n", report.Verified, report.Architecture, report.DType)

	bundle, err := inference.LoadTextModelBundle(context.Background(), dir, inference.TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             inference.TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
	})
	if err != nil {
		return err
	}
	defer bundle.Close()

	res, err := bundle.Generator.Generate(context.Background(), inference.TextRequest{Prompt: "hi", MaxNewTokens: 2})
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "stage=generate prompt_tokens=%d generated_tokens=%d\n", len(res.PromptTokenIDs), len(res.GeneratedIDs))
	fmt.Fprintln(out, "stage=fine_tune status=skipped reason=not_supported_in_this_bundle_workflow")

	srv, err := serving.New(serving.Config{}, serving.ModelInfo{ModelID: "demo", Version: "1", Revision: "demo-rev", Ready: true}, bundleInferAdapter{g: bundle.Generator})
	if err != nil {
		return err
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := bytes.NewBufferString(`{"input":{"prompt":"hi"}}`)
	resp, err := http.Post(ts.URL+"/v1/infer", "application/json", body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	payload, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var decoded map[string]any
	_ = json.Unmarshal(payload, &decoded)
	_, hasOutput := decoded["output"]
	fmt.Fprintf(out, "stage=serve status=%d has_output=%v\n", resp.StatusCode, hasOutput)
	fmt.Fprintf(out, "stage=export exported_bundle=%v\n", fileExists(filepath.Join(exportDir, "model-manifest.json")))
	return nil
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
