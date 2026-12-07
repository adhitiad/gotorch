package inference

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestModelArtifactValidateClone(t *testing.T) {
	a := &ModelArtifact{
		Format:   ModelFormatGGUF,
		Path:     "/models/llama.gguf",
		Revision: "r1",
		Metadata: map[string]string{"general.architecture": "llama"},
		TensorInfos: []TensorInfo{
			{Name: "token_embd.weight", DType: "F32", Dimensions: []int64{1024, 4096}, ByteSize: 16 * 1024 * 1024, QuantType: "none"},
		},
		Limits: ModelLimits{MaxInFlight: 1, MaxQueue: 1, MemoryLimitBytes: 1 << 30},
	}
	if err := a.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	cp := a.Clone()
	if cp == a {
		t.Fatal("Clone returned same pointer")
	}
	if cp.Format != ModelFormatGGUF || cp.Path != "/models/llama.gguf" {
		t.Fatalf("Clone fields mismatch: %+v", cp)
	}
	if len(cp.Metadata) != 1 || cp.Metadata["general.architecture"] != "llama" {
		t.Fatalf("Clone metadata mismatch: %+v", cp.Metadata)
	}
	if len(cp.TensorInfos) != 1 || cp.TensorInfos[0].Name != "token_embd.weight" {
		t.Fatalf("Clone tensor infos mismatch: %+v", cp.TensorInfos)
	}
	// Mutasi asli tidak boleh mempengaruhi clone.
	a.Metadata["general.architecture"] = "changed"
	if cp.Metadata["general.architecture"] != "llama" {
		t.Fatal("Clone metadata is aliased to original")
	}
}

func TestModelArtifactValidateRejects(t *testing.T) {
	cases := []struct {
		name string
		art  *ModelArtifact
		want error
	}{
		{"nil", nil, errs.ErrInvalidArgument},
		{"unknown format", &ModelArtifact{Format: ModelFormatUnknown, Path: "x"}, errs.ErrUnsupportedOperation},
		{"empty path", &ModelArtifact{Format: ModelFormatGGUF}, errs.ErrInvalidArgument},
		{"duplicate tensor", &ModelArtifact{
			Format: ModelFormatGGUF, Path: "x",
			TensorInfos: []TensorInfo{{Name: "a", DType: "F32"}, {Name: "a", DType: "F32"}},
			Limits:      ModelLimits{MaxInFlight: 1, MaxQueue: 1},
		}, errs.ErrInvalidSerialization},
		{"negative byte size", &ModelArtifact{
			Format: ModelFormatGGUF, Path: "x",
			TensorInfos: []TensorInfo{{Name: "a", DType: "F32", ByteSize: -1}},
		}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.art.Validate()
			if !errors.Is(err, tc.want) {
				t.Fatalf("Validate: got %v, want %v", err, tc.want)
			}
		})
	}
}

func TestTensorInfoValidate(t *testing.T) {
	if err := (TensorInfo{}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty tensor: got %v, want ErrInvalidArgument", err)
	}
	if err := (TensorInfo{Name: "a", ByteSize: -1}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative bytes: got %v, want ErrInvalidArgument", err)
	}
	if err := (TensorInfo{Name: "a", DType: "F32", Offset: -1}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative offset: got %v, want ErrInvalidArgument", err)
	}
	if err := (TensorInfo{Name: "a", DType: "F32", Dimensions: []int64{4}, ByteSize: 16, Offset: 0}).Validate(); err != nil {
		t.Fatalf("valid tensor: %v", err)
	}
}

func TestTensorInfoClone(t *testing.T) {
	ti := TensorInfo{Name: "a", DType: "F32", Dimensions: []int64{2, 3}, ByteSize: 24, Offset: 0, Alignment: 32, QuantType: "none"}
	cp := ti.clone()
	if cp.Name != ti.Name || cp.DType != ti.DType || cp.ByteSize != ti.ByteSize || cp.Offset != ti.Offset || cp.Alignment != ti.Alignment || cp.QuantType != ti.QuantType {
		t.Fatal("clone field mismatch")
	}
	if len(cp.Dimensions) != len(ti.Dimensions) {
		t.Fatal("clone dimensions length mismatch")
	}
	cp.Dimensions[0] = 99
	if ti.Dimensions[0] != 2 {
		t.Fatal("clone dimensions are aliased")
	}
}

func TestModelFormatString(t *testing.T) {
	if ModelFormatGGUF.String() != "gguf" {
		t.Fatalf("GGUF string: %q", ModelFormatGGUF.String())
	}
	if ModelFormatONNX.String() != "onnx" {
		t.Fatalf("ONNX string: %q", ModelFormatONNX.String())
	}
	if ModelFormatUnknown.String() == "gguf" {
		t.Fatal("unknown should not be gguf")
	}
	if ModelFormatSafetensors.String() != "safetensors" {
		t.Fatalf("Safetensors string: %q", ModelFormatSafetensors.String())
	}
	if ModelFormatNative.String() != "native" {
		t.Fatalf("Native string: %q", ModelFormatNative.String())
	}
}

func TestModelDescriptorValidateClone(t *testing.T) {
	d := &ModelDescriptor{
		ID:                    "llama",
		Version:               1,
		Kind:                  "decoder-only",
		Format:                ModelFormatGGUF,
		QuantType:             "Q4_0",
		DType:                 "F32",
		VocabularySize:        32000,
		HiddenSize:            4096,
		Layers:                32,
		QueryHeads:            32,
		KeyValueHeads:         8,
		MaxPositionEmbeddings: 4096,
		RoPETheta:             10000,
		TokenizerAlgorithm:    "byte",
		TokenizerAssets:       []string{"tokenizer.json"},
		ContextLimit:          4096,
		SupportedTasks:        []string{"text-generation"},
	}
	if err := d.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	cp := d.Clone()
	if cp == d {
		t.Fatal("Clone returned same pointer")
	}
	if cp.TokenizerAssets[0] != "tokenizer.json" {
		t.Fatal("Clone tokenizer assets mismatch")
	}
	cp.TokenizerAssets[0] = "changed"
	if d.TokenizerAssets[0] != "tokenizer.json" {
		t.Fatal("Clone tokenizer assets aliased")
	}
}

func TestModelDescriptorValidateRejects(t *testing.T) {
	cases := []struct {
		name string
		desc *ModelDescriptor
		want error
	}{
		{"nil", nil, errs.ErrInvalidArgument},
		{"empty id", &ModelDescriptor{}, errs.ErrInvalidArgument},
		{"bad kind", &ModelDescriptor{ID: "x", Kind: "unknown"}, errs.ErrInvalidArgument},
		{"invalid format", &ModelDescriptor{ID: "x", Kind: "decoder-only", Format: ModelFormatUnknown}, errs.ErrInvalidArgument},
		{"zero vocab", &ModelDescriptor{ID: "x", Kind: "decoder-only", Format: ModelFormatGGUF}, errs.ErrInvalidArgument},
		{"kv heads not dividing", &ModelDescriptor{
			ID: "x", Kind: "decoder-only", Format: ModelFormatGGUF,
			VocabularySize: 1, HiddenSize: 1, Layers: 1, QueryHeads: 3, KeyValueHeads: 2,
		}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.desc.Validate()
			if !errors.Is(err, tc.want) {
				t.Fatalf("Validate: got %v, want %v", err, tc.want)
			}
		})
	}
}

func TestModelManifestValidateClone(t *testing.T) {
	m := &ModelManifest{
		Architecture:        "llama",
		DescriptorID:        "llama",
		DescriptorVersion:   1,
		Revision:            "r1",
		TokenizerAssets:     []string{"tokenizer.json"},
		WeightSources:       []string{"model.gguf"},
		SourceDType:         "F16",
		LoadDType:           "F32",
		TiedWeights:         true,
		InferenceModes:      []string{"forward"},
		SupportedOperations: []string{"add", "matmul"},
		Checksums:           map[string]string{"model.gguf": "sha256:deadbeef"},
	}
	if err := m.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	cp := m.Clone()
	if cp == m {
		t.Fatal("Clone returned same pointer")
	}
	if cp.InferenceModes[0] != "forward" {
		t.Fatal("Clone inference modes mismatch")
	}
	cp.InferenceModes[0] = "changed"
	if m.InferenceModes[0] != "forward" {
		t.Fatal("Clone inference modes aliased")
	}
	if cp.Checksums["model.gguf"] != "sha256:deadbeef" {
		t.Fatal("Clone checksums mismatch")
	}
}

func TestModelManifestValidateRejects(t *testing.T) {
	cases := []struct {
		name string
		man  *ModelManifest
		want error
	}{
		{"nil", nil, errs.ErrInvalidArgument},
		{"empty architecture", &ModelManifest{}, errs.ErrInvalidArgument},
		{"empty descriptor id", &ModelManifest{Architecture: "x"}, errs.ErrInvalidArgument},
		{"zero version", &ModelManifest{Architecture: "x", DescriptorID: "y"}, errs.ErrInvalidArgument},
		{"no inference modes", &ModelManifest{Architecture: "x", DescriptorID: "y", DescriptorVersion: 1}, errs.ErrInvalidArgument},
		{"duplicate inference mode", &ModelManifest{
			Architecture: "x", DescriptorID: "y", DescriptorVersion: 1,
			InferenceModes: []string{"forward", "forward"},
		}, errs.ErrInvalidSerialization},
		{"empty checksum name", &ModelManifest{
			Architecture: "x", DescriptorID: "y", DescriptorVersion: 1,
			InferenceModes: []string{"forward"},
			Checksums:      map[string]string{"": "sha256:abc"},
		}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.man.Validate()
			if !errors.Is(err, tc.want) {
				t.Fatalf("Validate: got %v, want %v", err, tc.want)
			}
		})
	}
}

type stubLoadedModel struct {
	desc *ModelDescriptor
	man  *ModelManifest
}

func (s *stubLoadedModel) Descriptor() *ModelDescriptor { return s.desc }
func (s *stubLoadedModel) Manifest() *ModelManifest     { return s.man }
func (s *stubLoadedModel) Tokenizer() data.Tokenizer    { return nil }
func (s *stubLoadedModel) Forward(ctx context.Context, inputIDs []int64, cache any) (any, any, error) {
	return nil, nil, nil
}
func (s *stubLoadedModel) Close(ctx context.Context) error { return nil }

func TestModelSessionLifecycle(t *testing.T) {
	model := &stubLoadedModel{
		desc: &ModelDescriptor{ID: "x", Kind: "decoder-only", Format: ModelFormatGGUF, VocabularySize: 1, HiddenSize: 1, Layers: 1, QueryHeads: 1, MaxPositionEmbeddings: 1},
		man:  &ModelManifest{Architecture: "x", DescriptorID: "x", DescriptorVersion: 1, InferenceModes: []string{"forward"}},
	}
	s, err := NewModelSession(model, 4)
	if err != nil {
		t.Fatalf("NewModelSession: %v", err)
	}
	if s.Status() != SessionStatusNew {
		t.Fatalf("status=%s want new", s.Status())
	}
	if err := s.SetInferFunc(func(ctx context.Context, input any) (any, error) { return input, nil }); err != nil {
		t.Fatalf("SetInferFunc: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if s.Status() != SessionStatusRunning {
		t.Fatalf("status=%s want running", s.Status())
	}
	out, err := s.Infer(context.Background(), "hello")
	if err != nil || out != "hello" {
		t.Fatalf("Infer: %v, %v", out, err)
	}
	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if s.Status() != SessionStatusStopped {
		t.Fatalf("status=%s want stopped", s.Status())
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if s.Status() != SessionStatusClosed {
		t.Fatalf("status=%s want closed", s.Status())
	}
	// Idempotent close.
	if err := s.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestModelSessionRejects(t *testing.T) {
	model := &stubLoadedModel{
		desc: &ModelDescriptor{ID: "x", Kind: "decoder-only", Format: ModelFormatGGUF, VocabularySize: 1, HiddenSize: 1, Layers: 1, QueryHeads: 1, MaxPositionEmbeddings: 1},
		man:  &ModelManifest{Architecture: "x", DescriptorID: "x", DescriptorVersion: 1, InferenceModes: []string{"forward"}},
	}
	if _, err := NewModelSession(nil, 4); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil model: got %v, want ErrInvalidArgument", err)
	}
	if _, err := NewModelSession(model, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero batch: got %v, want ErrInvalidArgument", err)
	}
	s, _ := NewModelSession(model, 1)
	if err := s.SetInferFunc(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil infer: got %v, want ErrInvalidArgument", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	// SetInferFunc after start rejected.
	if err := s.SetInferFunc(func(ctx context.Context, input any) (any, error) { return input, nil }); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("SetInferFunc after start: got %v, want ErrInvalidState", err)
	}
	_ = s.Close()
}
