package registry

import (
	"strings"
	"testing"
)

func validModelManifest() ModelManifest {
	return ModelManifest{
		SchemaVersion: ModelManifestSchemaVersion,
		Model:         ModelIdentity{Name: "llama-local", Family: "llama"},
		Revision:      "rev-2026-01",
		Artifacts: []ManifestTensorFile{{
			Name: "weights", Path: "model.safetensors", Digest: "sha256:" + strings.Repeat("a", 64), Size: 16, Format: "safetensors", Role: "weights",
		}},
		Architecture:        ManifestArchitecture{Name: "llama", Variant: "3"},
		Tokenizer:           ManifestTokenizer{Type: "bpe", Config: "tokenizer.json", Files: []string{"tokenizer.json"}, Required: true},
		DTypes:              []string{"fp16"},
		Quantization:        []ManifestQuantization{{Method: "q4_0", Bits: 4, Group: 32, Weight: "int4", Compute: "fp16"}},
		AdapterDependencies: []ManifestAdapterDependency{{Name: "chat-lora", Type: "lora", Revision: "v1", Digest: "sha256:" + strings.Repeat("b", 64), Required: false}},
		Context:             ManifestContextLimits{MaxContextTokens: 8192, MaxBatchTokens: 4096, MaxBatchSize: 8},
		Runtime:             ManifestRuntimeRequirements{MinRuntimeVersion: "1.0.0", RequiredOps: []string{"matmul"}, RequiredFeatures: []string{"cpu"}},
		License:             "apache-2.0",
		Source:              ManifestSource{Publisher: "example", URL: "https://example.com/model", Commit: "abc123"},
		Provenance:          ManifestProvenance{CreatedAt: "2026-12-08T00:00:00Z", Builder: "gotorch-ci", SourceDigest: "sha256:" + strings.Repeat("c", 64)},
		Status:              ManifestStatusSupported,
	}
}

func TestModelManifestValidateAndRoundTrip(t *testing.T) {
	m := validModelManifest()
	data, err := MarshalModelManifest(&m)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	got, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got.Model.Name != m.Model.Name || got.Revision != m.Revision || got.Status != m.Status {
		t.Fatalf("round trip mismatch: %+v", got)
	}
	if len(got.Artifacts) != 1 || got.Artifacts[0].Format != "safetensors" {
		t.Fatalf("artifacts mismatch: %+v", got.Artifacts)
	}
}

func TestModelManifestUnsupportedStatusIsExplicit(t *testing.T) {
	m := validModelManifest()
	m.Status = ManifestStatusUnsupported
	m.Runtime.RequiredOps = []string{"unknown-op"}
	if err := m.Validate(); err != nil {
		t.Fatalf("unsupported manifest should be structurally valid: %v", err)
	}
}

func TestModelManifestRejectsUnknownField(t *testing.T) {
	data := `{"schema_version":1,"model":{"name":"llama-local"},"revision":"r1","artifacts":[{"name":"weights","path":"model.safetensors","digest":"sha256:` + strings.Repeat("a", 64) + `","size_bytes":1,"format":"safetensors"}],"architecture":{"name":"llama"},"status":"supported","surprise":true}`
	_, err := ParseModelManifest([]byte(data), MaxManifestFileBytes)
	if err == nil || !strings.Contains(err.Error(), "model manifest") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}

func TestModelManifestRejectsMissingMandatoryFields(t *testing.T) {
	cases := []func(ModelManifest) ModelManifest{
		func(m ModelManifest) ModelManifest { m.SchemaVersion = 0; return m },
		func(m ModelManifest) ModelManifest { m.SchemaVersion = 99; return m },
		func(m ModelManifest) ModelManifest { m.Revision = ""; return m },
		func(m ModelManifest) ModelManifest { m.Artifacts = nil; return m },
		func(m ModelManifest) ModelManifest { m.Architecture.Name = ""; return m },
		func(m ModelManifest) ModelManifest { m.Status = ""; return m },
		func(m ModelManifest) ModelManifest { m.Model.Name = ""; return m },
	}
	for i, mutate := range cases {
		m := mutate(validModelManifest())
		if err := m.Validate(); err == nil {
			t.Fatalf("case %d: expected validation error", i)
		}
	}
}

func TestModelManifestRejectsInvalidDigestAndDuplicate(t *testing.T) {
	m := validModelManifest()
	m.Artifacts[0].Digest = "not-a-digest"
	if err := m.Validate(); err == nil {
		t.Fatal("expected digest error")
	}
	m = validModelManifest()
	m.Artifacts = append(m.Artifacts, m.Artifacts[0])
	if err := m.Validate(); err == nil {
		t.Fatal("expected duplicate artifact error")
	}
}

func TestModelManifestRejectsBadSourceURL(t *testing.T) {
	m := validModelManifest()
	m.Source.URL = "ftp://example.com/model"
	if err := m.Validate(); err == nil {
		t.Fatal("expected source url scheme error")
	}
}
