package inference

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

func TestNewGGUFModelLoaderRejects(t *testing.T) {
	if _, err := NewGGUFModelLoader(nil, nil, LoadOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil artifact: got %v, want ErrInvalidArgument", err)
	}
	art := &ModelArtifact{Format: ModelFormatONNX, Path: "x"}
	if _, err := NewGGUFModelLoader(art, nil, LoadOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-GGUF artifact: got %v, want ErrInvalidArgument", err)
	}
	art.Format = ModelFormatGGUF
	if _, err := NewGGUFModelLoader(art, nil, LoadOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil file: got %v, want ErrInvalidArgument", err)
	}
}

func TestGGUFModelLoaderLoadRejectsNilContext(t *testing.T) {
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: "x"}
	file := &interop.GGUFFile{}
	l, err := NewGGUFModelLoader(art, file, LoadOptions{})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := l.Load(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context: got %v, want ErrInvalidArgument", err)
	}
}

func TestBuildDescriptorMissingArchitecture(t *testing.T) {
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: "x"}
	file := &interop.GGUFFile{}
	l, _ := NewGGUFModelLoader(art, file, LoadOptions{})
	_, err := l.buildDescriptor()
	if !errors.Is(err, errs.ErrUnsupportedArchitecture) {
		t.Fatalf("missing arch: got %v, want ErrUnsupportedArchitecture", err)
	}
}

func TestBuildDescriptorUnsupportedArchitecture(t *testing.T) {
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: "x"}
	file := &interop.GGUFFile{}
	_, _ = NewGGUFModelLoader(art, file, LoadOptions{})
	// We cannot easily inject metadata into GGUFFile (unexported fields),
	// so we test the architecture set directly instead.
	if _, ok := ggufArchitectureSet["llama"]; !ok {
		t.Fatal("llama should be in supported architecture set")
	}
	if _, ok := ggufArchitectureSet["bert"]; ok {
		t.Fatal("bert should not be in supported architecture set")
	}
}

func TestSupportedGGUFArchitectures(t *testing.T) {
	archs := SupportedGGUFArchitectures()
	if len(archs) == 0 {
		t.Fatal("expected at least one supported GGUF architecture")
	}
	for i := 1; i < len(archs); i++ {
		if archs[i-1] >= archs[i] {
			t.Fatalf("architectures not sorted: %v", archs)
		}
	}
	found := false
	for _, a := range archs {
		if a == "llama" {
			found = true
		}
	}
	if !found {
		t.Fatal("llama should be supported")
	}
}

func TestGGUFTensorNamesForArch(t *testing.T) {
	names, err := GGUFTensorNamesForArch("llama", 2)
	if err != nil {
		t.Fatalf("GGUFTensorNamesForArch: %v", err)
	}
	if len(names) != 3+9*2 {
		t.Fatalf("expected %d tensor names for 2 layers, got %d", 3+9*2, len(names))
	}
	if names[0] != "token_embd.weight" {
		t.Fatalf("first tensor should be token_embd.weight, got %q", names[0])
	}
	_, err = GGUFTensorNamesForArch("bert", 2)
	if !errors.Is(err, errs.ErrUnsupportedArchitecture) {
		t.Fatalf("unsupported arch: got %v, want ErrUnsupportedArchitecture", err)
	}
	_, err = GGUFTensorNamesForArch("llama", 0)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero layers: got %v, want ErrInvalidArgument", err)
	}
}

func TestGGUFModelLoaderValidateTensors(t *testing.T) {
	art := &ModelArtifact{
		Format: ModelFormatGGUF,
		Path:   "x",
		TensorInfos: []TensorInfo{
			{Name: "token_embd.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "output.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
		},
	}
	file := &interop.GGUFFile{}
	l, _ := NewGGUFModelLoader(art, file, LoadOptions{})
	desc := &ModelDescriptor{Layers: 1, VocabularySize: 4}
	if err := l.validateTensors(desc); !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("missing tensors: got %v, want ErrMissingWeights", err)
	}
	// Add all expected tensors for 1 layer.
	full := &ModelArtifact{
		Format: ModelFormatGGUF,
		Path:   "x",
		TensorInfos: []TensorInfo{
			{Name: "token_embd.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "output_norm.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "output.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.attn_norm.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.attn_q.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.attn_k.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.attn_v.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.attn_output.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.ffn_norm.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.ffn_gate.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.ffn_down.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
			{Name: "blk.0.ffn_up.weight", DType: "F32", Dimensions: []int64{4}, ByteSize: 16},
		},
	}
	l2, _ := NewGGUFModelLoader(full, file, LoadOptions{})
	if err := l2.validateTensors(desc); err != nil {
		t.Fatalf("validateTensors with all tensors: %v", err)
	}
}
