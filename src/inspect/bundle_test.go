package inspect

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

func TestBundleMissingDir(t *testing.T) {
	if _, err := Bundle(""); err == nil {
		t.Fatal("expected error")
	}
	if _, err := Bundle("no-such-dir"); err == nil {
		t.Fatal("expected error")
	}
}

func TestBundleVerifyOfflineSmoke(t *testing.T) {
	arch, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	plan := &interop.HuggingFacePlan{Architecture: arch, DType: dtype.Float32, VocabularySize: 11, ModelDim: 8, HiddenDim: 16, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 4, Layers: 1, MaxPositionEmbeddings: 16, RoPETheta: 10000}
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("missing descriptor")
	}
	model, err := transformer.NewDecoderOnlyModel("smoke", desc, transformer.ModelConfig{VocabularySize: 11, HiddenDim: 8, Layers: 1, QueryHeads: 2, KeyValueHeads: 1, IntermediateDim: 16, MaxSeqLen: 16, RoPETheta: 10000, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "bundle")
	if _, err := interop.ExportDecoderOnlyModel(plan, model, dir, interop.ExportOptions{Revision: "smoke-rev"}); err != nil {
		t.Fatal(err)
	}
	info, err := Bundle(dir)
	if err != nil {
		t.Fatalf("Bundle verify: %v", err)
	}
	if !info.Verified || info.Architecture != "llama" || info.Revision != "smoke-rev" {
		t.Fatalf("unexpected info: %+v", info)
	}
	if len(info.Checksums) == 0 {
		t.Fatalf("expected checksums in verified bundle: %+v", info)
	}
	// Ensure offline verification path works without loading tensors.
	_, _, err = interop.ReadModelBundlePlan(dir)
	if err != nil {
		t.Fatalf("ReadModelBundlePlan: %v", err)
	}
	_ = context.Background()
}
