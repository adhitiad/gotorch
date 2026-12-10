package interop

import (
	"bytes"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func artifactTestDigest(fill string) string { return "sha256:" + strings.Repeat(fill, 64) }

func artifactTestManifest() ArtifactManifest {
	return ArtifactManifest{
		SchemaVersion: ArtifactSchemaVersion,
		ArtifactID:    "example/model:rev1",
		Kind:          ArtifactKindStorage,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Producer:      "example-producer",
		Revision:      "83212e1e2b3cfd6958f3707877bb878945dea8ee",
		Files: []ArtifactFile{
			{Name: "config.json", Role: ArtifactFileRoleConfig, SizeBytes: 120, SHA256: artifactTestDigest("a")},
			{Name: "model.safetensors", Role: ArtifactFileRoleWeights, SizeBytes: 269030016, SHA256: artifactTestDigest("b")},
			{Name: "tokenizer.json", Role: ArtifactFileRoleTokenizer, SizeBytes: 7000},
		},
		Architecture: &ArtifactArchitectureRef{ModelType: "llama", Class: "LlamaForCausalLM", DescriptorID: "decoder-only"},
		Tokenizer: &ArtifactTokenizerRef{
			Format:           "huggingface",
			Files:            []string{"tokenizer.json"},
			VocabularySize:   49152,
			VocabularyDigest: artifactTestDigest("c"),
		},
		Quantization: &ArtifactQuantization{Encoding: "ggml-q4_0", Bits: 4, GroupSize: 32, WeightDType: "q4_0", ComputeDType: "float32"},
		License:      "Apache-2.0",
		Provenance:   ArtifactProvenance{Publisher: "Example", SourceURL: "https://example.invalid/model", Commit: "83212e1e2b3c"},
	}
}

func TestArtifactManifestValidateAndRoundTrip(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	manifest := artifactTestManifest()
	if err := manifest.Validate(limits); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
	data, err := MarshalArtifactManifest(manifest, limits)
	if err != nil {
		t.Fatalf("marshal valid manifest: %v", err)
	}
	parsed, err := ParseArtifactManifest(data, limits)
	if err != nil {
		t.Fatalf("parse marshaled manifest: %v", err)
	}
	dataAgain, err := MarshalArtifactManifest(*parsed, limits)
	if err != nil {
		t.Fatalf("re-marshal parsed manifest: %v", err)
	}
	if !bytes.Equal(data, dataAgain) {
		t.Fatalf("manifest round-trip is not byte-identical:\n%s\n%s", data, dataAgain)
	}
	if parsed.ArtifactID != manifest.ArtifactID || len(parsed.Files) != 3 || parsed.Files[1].Name != "model.safetensors" {
		t.Fatalf("parsed manifest = %+v", parsed)
	}
	clone := manifest.Clone()
	clone.Files[0].Name = "mutated.json"
	clone.Tokenizer.Files[0] = "mutated.json"
	if manifest.Files[0].Name == "mutated.json" || manifest.Tokenizer.Files[0] == "mutated.json" {
		t.Fatal("manifest Clone shares slices with the original")
	}
}

func TestArtifactManifestMarshalCanonicalizesOrder(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	manifest := artifactTestManifest()
	manifest.Files[0], manifest.Files[2] = manifest.Files[2], manifest.Files[0]
	if err := manifest.Validate(limits); err == nil {
		t.Fatal("unsorted files must fail direct Validate; only Marshal canonicalizes")
	}
	data, err := MarshalArtifactManifest(manifest, limits)
	if err != nil {
		t.Fatalf("marshal unsorted manifest: %v", err)
	}
	parsed, err := ParseArtifactManifest(data, limits)
	if err != nil {
		t.Fatalf("parse canonical manifest: %v", err)
	}
	if parsed.Files[0].Name != "config.json" || parsed.Files[2].Name != "tokenizer.json" {
		t.Fatalf("canonical files not sorted: %+v", parsed.Files)
	}
}

func TestArtifactManifestRejections(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	tests := []struct {
		name   string
		mutate func(*ArtifactManifest)
		want   error
	}{
		{name: "missing schema version", mutate: func(m *ArtifactManifest) { m.SchemaVersion = 0 }, want: errs.ErrInvalidArgument},
		{name: "future schema version", mutate: func(m *ArtifactManifest) { m.SchemaVersion = 2 }, want: errs.ErrUnsupportedSerializationVersion},
		{name: "kind format mismatch", mutate: func(m *ArtifactManifest) { m.Kind = ArtifactKindGraph }, want: errs.ErrInvalidArgument},
		{name: "quantization kind cannot be top level", mutate: func(m *ArtifactManifest) { m.Kind = ArtifactKindQuantization }, want: errs.ErrUnsupportedOperation},
		{name: "future format version", mutate: func(m *ArtifactManifest) { m.FormatVersion = "2" }, want: errs.ErrUnsupportedSerializationVersion},
		{name: "noncanonical format version", mutate: func(m *ArtifactManifest) { m.FormatVersion = "01" }, want: errs.ErrInvalidArgument},
		{name: "duplicate file name", mutate: func(m *ArtifactManifest) { m.Files[1].Name = m.Files[0].Name }, want: errs.ErrInvalidArgument},
		{name: "missing weights role", mutate: func(m *ArtifactManifest) { m.Files[1].Role = ArtifactFileRoleMetadata }, want: errs.ErrInvalidArgument},
		{name: "uppercase digest", mutate: func(m *ArtifactManifest) { m.Files[0].SHA256 = artifactTestDigest("A") }, want: errs.ErrInvalidArgument},
		{name: "undeclared tokenizer file", mutate: func(m *ArtifactManifest) { m.Tokenizer.Files = []string{"missing.json"} }, want: errs.ErrInvalidArgument},
		{name: "quantization bits out of range", mutate: func(m *ArtifactManifest) { m.Quantization.Bits = 99 }, want: errs.ErrInvalidArgument},
		{name: "provenance url with credentials", mutate: func(m *ArtifactManifest) { m.Provenance.SourceURL = "https://user:secret@example.invalid/model" }, want: errs.ErrInvalidArgument},
		{name: "producer surrounding whitespace", mutate: func(m *ArtifactManifest) { m.Producer = " example" }, want: errs.ErrInvalidArgument},
		{name: "negative file size", mutate: func(m *ArtifactManifest) { m.Files[0].SizeBytes = -1 }, want: errs.ErrInvalidArgument},
		{name: "path traversal file", mutate: func(m *ArtifactManifest) { m.Files[0].Name = "../config.json" }, want: errs.ErrInvalidArgument},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			manifest := artifactTestManifest()
			tc.mutate(&manifest)
			if err := manifest.Validate(limits); !errors.Is(err, tc.want) {
				t.Fatalf("Validate error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}
}

func TestArtifactManifestParseStrictJSON(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	data, err := MarshalArtifactManifest(artifactTestManifest(), limits)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("unknown top-level field", func(t *testing.T) {
		raw := append([]byte(nil), data[:len(data)-1]...)
		raw = append(raw, []byte(`,"future_field":true}`)...)
		if _, err := ParseArtifactManifest(raw, limits); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("error = %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("duplicate top-level key", func(t *testing.T) {
		raw := append([]byte(nil), data[:len(data)-1]...)
		raw = append(raw, []byte(`,"artifact_id":"other"}`)...)
		if _, err := ParseArtifactManifest(raw, limits); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("error = %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("duplicate nested key", func(t *testing.T) {
		raw := strings.Replace(string(data), `"name":"config.json"`, `"name":"config.json","name":"other.json"`, 1)
		if _, err := ParseArtifactManifest([]byte(raw), limits); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("error = %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("unknown nested field", func(t *testing.T) {
		raw := strings.Replace(string(data), `"size_bytes":120`, `"size_bytes":120,"future":1`, 1)
		if _, err := ParseArtifactManifest([]byte(raw), limits); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("error = %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("trailing content", func(t *testing.T) {
		raw := append(append([]byte(nil), data...), []byte(" garbage")...)
		if _, err := ParseArtifactManifest(raw, limits); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("error = %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("oversized manifest", func(t *testing.T) {
		small := limits
		small.MaxManifestBytes = 8
		if _, err := ParseArtifactManifest(data, small); !IsResourceLimit(err) {
			t.Fatalf("error = %v, want ResourceLimitError", err)
		}
	})
}

func artifactTestTensorManifest() CanonicalTensorManifest {
	return CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    "example/model:rev1",
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Architecture:  &ArtifactArchitectureRef{ModelType: "llama", Class: "LlamaForCausalLM", DescriptorID: "decoder-only"},
		ConfigFiles:   []string{"config.json"},
		Tokenizer:     &ArtifactTokenizerRef{Format: "huggingface", Files: []string{"tokenizer.json"}, VocabularySize: 49152},
		Files: []ArtifactFile{
			{Name: "config.json", Role: ArtifactFileRoleConfig, SizeBytes: 120},
			{Name: "model.safetensors", Role: ArtifactFileRoleWeights, SizeBytes: 32},
			{Name: "tokenizer.json", Role: ArtifactFileRoleTokenizer, SizeBytes: 7000},
		},
		Tensors: []CanonicalTensor{
			{Name: "embedding.weight", Shape: []int64{2, 2}, DType: "float32", Layout: "contiguous", ByteOrder: "little", StorageEncoding: "raw", File: "model.safetensors", ByteOffset: 0, ByteSize: 16, AliasID: "tie-embedding"},
			{Name: "final_norm.weight", Shape: []int64{2}, DType: "float32", Layout: "contiguous", ByteOrder: "little", StorageEncoding: "raw", File: "model.safetensors", ByteOffset: 16, ByteSize: 8},
			{Name: "lm_head.weight", Shape: []int64{2, 2}, DType: "float32", Layout: "contiguous", ByteOrder: "little", StorageEncoding: "raw", File: "model.safetensors", ByteOffset: 0, ByteSize: 16, AliasID: "tie-embedding"},
		},
	}
}

func TestCanonicalTensorManifestValidateAndRoundTrip(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	manifest := artifactTestTensorManifest()
	if err := manifest.Validate(limits); err != nil {
		t.Fatalf("valid canonical tensor manifest rejected: %v", err)
	}
	data, err := MarshalCanonicalTensorManifest(manifest, limits)
	if err != nil {
		t.Fatalf("marshal canonical tensor manifest: %v", err)
	}
	parsed, err := ParseCanonicalTensorManifest(data, limits)
	if err != nil {
		t.Fatalf("parse marshaled tensor manifest: %v", err)
	}
	dataAgain, err := MarshalCanonicalTensorManifest(*parsed, limits)
	if err != nil {
		t.Fatalf("re-marshal parsed tensor manifest: %v", err)
	}
	if !bytes.Equal(data, dataAgain) {
		t.Fatalf("tensor manifest round-trip is not byte-identical:\n%s\n%s", data, dataAgain)
	}

	quantized := artifactTestTensorManifest()
	quantized.Tensors[1].DType = "q4_0"
	quantized.Tensors[1].StorageEncoding = "ggml-block"
	quantized.Tensors[1].Quantization = &ArtifactQuantization{Encoding: "ggml-q4_0", Bits: 4, GroupSize: 32, WeightDType: "q4_0", ComputeDType: "float32"}
	if err := quantized.Validate(limits); err != nil {
		t.Fatalf("quantized canonical tensor should validate without fixed-width size check: %v", err)
	}
}

func TestCanonicalTensorManifestRejections(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	tests := []struct {
		name   string
		mutate func(*CanonicalTensorManifest)
		want   error
	}{
		{name: "duplicate tensor name", mutate: func(m *CanonicalTensorManifest) { m.Tensors[2].Name = "embedding.weight" }, want: errs.ErrInvalidArgument},
		{name: "unsorted tensors", mutate: func(m *CanonicalTensorManifest) { m.Tensors[0], m.Tensors[1] = m.Tensors[1], m.Tensors[0] }, want: errs.ErrInvalidArgument},
		{name: "offset beyond file", mutate: func(m *CanonicalTensorManifest) { m.Tensors[1].ByteOffset = 28 }, want: errs.ErrOutOfBounds},
		{name: "offset plus size overflow", mutate: func(m *CanonicalTensorManifest) { m.Tensors[1].ByteOffset = math.MaxInt64 - 1 }, want: errs.ErrShapeOverflow},
		{name: "shape element overflow", mutate: func(m *CanonicalTensorManifest) { m.Tensors[0].Shape = []int64{1 << 32, 1 << 32} }, want: errs.ErrShapeOverflow},
		{name: "negative dimension", mutate: func(m *CanonicalTensorManifest) { m.Tensors[0].Shape = []int64{-1, 2} }, want: errs.ErrInvalidArgument},
		{name: "byte size mismatch", mutate: func(m *CanonicalTensorManifest) { m.Tensors[1].ByteSize = 4 }, want: errs.ErrInvalidArgument},
		{name: "contiguous strides mismatch", mutate: func(m *CanonicalTensorManifest) { m.Tensors[0].Strides = []int64{1, 2} }, want: errs.ErrInvalidArgument},
		{name: "conflicting alias", mutate: func(m *CanonicalTensorManifest) {
			m.Tensors[2].ByteOffset = 16
			m.Tensors[2].ByteSize = 16
			m.Files[1].SizeBytes = 32
		}, want: errs.ErrInvalidArgument},
		{name: "overlapping non-alias ranges", mutate: func(m *CanonicalTensorManifest) { m.Tensors[2].AliasID = "" }, want: errs.ErrInvalidSerialization},
		{name: "undeclared tensor file", mutate: func(m *CanonicalTensorManifest) { m.Tensors[0].File = "missing.safetensors" }, want: errs.ErrInvalidArgument},
		{name: "unknown fixed-width dtype", mutate: func(m *CanonicalTensorManifest) { m.Tensors[1].DType = "float99" }, want: errs.ErrUnsupportedDType},
		{name: "undeclared config file", mutate: func(m *CanonicalTensorManifest) { m.ConfigFiles = []string{"missing.json"} }, want: errs.ErrInvalidArgument},
		{name: "future schema version", mutate: func(m *CanonicalTensorManifest) { m.SchemaVersion = 99 }, want: errs.ErrUnsupportedSerializationVersion},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			manifest := artifactTestTensorManifest()
			tc.mutate(&manifest)
			if err := manifest.Validate(limits); !errors.Is(err, tc.want) {
				t.Fatalf("Validate error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}
}

func TestCanonicalTensorManifestParseStrictJSON(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	data, err := MarshalCanonicalTensorManifest(artifactTestTensorManifest(), limits)
	if err != nil {
		t.Fatal(err)
	}
	raw := strings.Replace(string(data), `"name":"embedding.weight"`, `"name":"embedding.weight","name":"embedding.weight"`, 1)
	if _, err := ParseCanonicalTensorManifest([]byte(raw), limits); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("duplicate nested tensor key error = %v, want ErrInvalidSerialization", err)
	}
}
