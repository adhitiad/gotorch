package registry

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func validInterchangeManifest() ModelManifest {
	m := validModelManifest()
	m.Tokenizer.VocabularyDigest = "sha256:" + strings.Repeat("d", 64)
	m.Tokenizer.VocabularySize = 32000
	m.Tokenizer.SpecialTokens = map[string]int64{"bos": 1, "eos": 2}
	m.TensorSchemas = []ManifestTensorSchema{
		{Name: "model.embed_tokens.weight", Shape: []int64{32000, 4096}, DType: "F16", Layout: "contiguous"},
		{Name: "model.norm.weight", Shape: []int64{4096}, DType: "F32"},
		{Name: "model.scalar.bias", Shape: nil, DType: "F32", Layout: "contiguous"},
	}
	m.OperatorRequirements = []ManifestOperatorRequirement{
		{Name: "Gather", Opset: 13},
		{Name: "MatMul", Opset: 13},
	}
	m.Conversion = &ManifestConversionReport{
		Tool:          "external-exporter",
		SourceFormat:  "safetensors",
		TargetFormat:  "gguf",
		DroppedFields: []string{"optimizer_state"},
		Warnings:      []string{"norm weights kept in fp32"},
	}
	return m
}

func TestInterchangeManifestRoundTrip(t *testing.T) {
	m := validInterchangeManifest()
	if err := m.Validate(); err != nil {
		t.Fatalf("valid interchange manifest rejected: %v", err)
	}
	data, err := MarshalModelManifest(&m)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	got, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got.SchemaVersion != ModelManifestSchemaVersion {
		t.Errorf("schema version = %d, want %d", got.SchemaVersion, ModelManifestSchemaVersion)
	}
	if len(got.TensorSchemas) != 3 || got.TensorSchemas[0].Shape[1] != 4096 {
		t.Fatalf("tensor schemas mismatch: %+v", got.TensorSchemas)
	}
	if got.OperatorRequirements[1].Name != "MatMul" || got.OperatorRequirements[1].Opset != 13 {
		t.Fatalf("operator requirements mismatch: %+v", got.OperatorRequirements)
	}
	if got.Tokenizer.SpecialTokens["eos"] != 2 || got.Tokenizer.VocabularySize != 32000 {
		t.Fatalf("tokenizer interchange fields mismatch: %+v", got.Tokenizer)
	}
	if got.Conversion == nil || len(got.Conversion.DroppedFields) != 1 {
		t.Fatalf("conversion report mismatch: %+v", got.Conversion)
	}
	if got.Provenance.Builder != m.Provenance.Builder || got.License != m.License || got.Source.Commit != m.Source.Commit {
		t.Errorf("provenance/license/source revision not preserved: %+v", got)
	}
}

func TestInterchangeManifestCloneIsDeep(t *testing.T) {
	m := validInterchangeManifest()
	clone := m.Clone()
	clone.TensorSchemas[0].Shape[0] = 1
	clone.Tokenizer.SpecialTokens["bos"] = 99
	clone.Conversion.DroppedFields[0] = "mutated"
	if m.TensorSchemas[0].Shape[0] != 32000 || m.Tokenizer.SpecialTokens["bos"] != 1 || m.Conversion.DroppedFields[0] != "optimizer_state" {
		t.Fatal("Clone must not alias interchange slices, shapes, maps, or the conversion report")
	}
}

func TestInterchangeLegacyV1ManifestStillValidates(t *testing.T) {
	m := validModelManifest()
	m.SchemaVersion = ModelManifestSchemaVersionV1
	if err := m.Validate(); err != nil {
		t.Fatalf("legacy v1 manifest without interchange fields rejected: %v", err)
	}
	data, err := MarshalModelManifest(&m)
	if err != nil {
		t.Fatalf("marshal v1: %v", err)
	}
	got, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse v1: %v", err)
	}
	if got.SchemaVersion != ModelManifestSchemaVersionV1 {
		t.Errorf("v1 manifest rewritten to version %d", got.SchemaVersion)
	}
}

func TestInterchangeV1WithNewFieldsRejected(t *testing.T) {
	mutations := []func(*ModelManifest){
		func(m *ModelManifest) { m.TensorSchemas = validInterchangeManifest().TensorSchemas },
		func(m *ModelManifest) { m.OperatorRequirements = validInterchangeManifest().OperatorRequirements },
		func(m *ModelManifest) { m.Conversion = validInterchangeManifest().Conversion },
		func(m *ModelManifest) { m.Tokenizer.VocabularySize = 100 },
		func(m *ModelManifest) { m.Tokenizer.SpecialTokens = map[string]int64{"bos": 1} },
	}
	for i, mutate := range mutations {
		m := validModelManifest()
		m.SchemaVersion = ModelManifestSchemaVersionV1
		mutate(&m)
		if err := m.Validate(); err == nil {
			t.Errorf("case %d: v1 manifest with interchange fields must be rejected", i)
		}
	}
}

func TestInterchangeManifestRejectsInvalidFields(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*ModelManifest)
	}{
		{"duplicate tensor name", func(m *ModelManifest) {
			m.TensorSchemas = append(m.TensorSchemas, m.TensorSchemas[0])
		}},
		{"negative dimension", func(m *ModelManifest) { m.TensorSchemas[0].Shape[0] = -1 }},
		{"rank overflow numel", func(m *ModelManifest) {
			m.TensorSchemas[0].Shape = []int64{1 << 32, 1 << 32}
		}},
		{"single dimension beyond cap", func(m *ModelManifest) {
			m.TensorSchemas[0].Shape = []int64{MaxTensorSchemaDimension + 1}
		}},
		{"unknown layout", func(m *ModelManifest) { m.TensorSchemas[0].Layout = "column-major-ish" }},
		{"empty tensor dtype", func(m *ModelManifest) { m.TensorSchemas[0].DType = "" }},
		{"bad vocabulary digest", func(m *ModelManifest) { m.Tokenizer.VocabularyDigest = "sha256:xyz" }},
		{"negative vocabulary size", func(m *ModelManifest) { m.Tokenizer.VocabularySize = -5 }},
		{"special token outside vocabulary", func(m *ModelManifest) {
			m.Tokenizer.SpecialTokens = map[string]int64{"huge": 32000}
		}},
		{"duplicate special token id", func(m *ModelManifest) {
			m.Tokenizer.SpecialTokens = map[string]int64{"a": 7, "b": 7}
		}},
		{"negative operator opset", func(m *ModelManifest) { m.OperatorRequirements[0].Opset = -1 }},
		{"duplicate operator requirement", func(m *ModelManifest) {
			m.OperatorRequirements = append(m.OperatorRequirements, m.OperatorRequirements[0])
		}},
		{"conversion without tool", func(m *ModelManifest) { m.Conversion.Tool = "" }},
		{"conversion unsorted dropped fields", func(m *ModelManifest) {
			m.Conversion.DroppedFields = []string{"zeta", "alpha"}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := validInterchangeManifest()
			tc.mutate(&m)
			if err := m.Validate(); err == nil {
				t.Fatalf("manifest with %s must be rejected", tc.name)
			}
		})
	}
}

func TestInterchangeUnknownNestedFieldRejected(t *testing.T) {
	m := validInterchangeManifest()
	data, err := MarshalModelManifest(&m)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	injected := strings.Replace(string(data), `"dtype": "F16"`, `"dtype": "F16", "surprise": true`, 1)
	if injected == string(data) {
		t.Fatal("test setup: dtype field not found in marshaled manifest")
	}
	if _, err := ParseModelManifest([]byte(injected), MaxManifestFileBytes); err == nil {
		t.Fatal("unknown nested interchange field must be rejected by the closed parser")
	}
}

func TestResolveManifestOperatorOpset(t *testing.T) {
	m := validInterchangeManifest()
	caps := RuntimeCapabilities{
		RuntimeVersion:   "2.0.0",
		Architectures:    []string{"llama"},
		TokenizerTypes:   []string{"bpe"},
		DTypes:           []string{"fp16"},
		Operators:        []string{"Gather", "MatMul", "matmul"},
		MaxContextTokens: 8192,
	}
	caps.MaxOperatorOpset = 13
	result, err := ResolveManifest(&m, caps)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if result.Status != ResolutionCompatible {
		t.Fatalf("opset 13 manifest against opset-13 runtime = %s (%v), want compatible", result.Status, result.Reasons)
	}

	caps.MaxOperatorOpset = 12
	result, err = ResolveManifest(&m, caps)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if result.Status != ResolutionUnsupported {
		t.Fatalf("opset 13 manifest against opset-12 runtime = %s, want unsupported", result.Status)
	}

	caps.MaxOperatorOpset = 0
	result, err = ResolveManifest(&m, caps)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if result.Status != ResolutionUnsupported {
		t.Fatalf("opset requirement against undeclared opset limit = %s, want unsupported (fail closed)", result.Status)
	}
}

func TestResolveManifestOpsetAppliesOnlyToDefaultDomain(t *testing.T) {
	m := validInterchangeManifest()
	m.OperatorRequirements = append(m.OperatorRequirements, ManifestOperatorRequirement{
		Name: "CustomOp", Domain: "custom.domain", Opset: 99,
	})
	caps := RuntimeCapabilities{
		RuntimeVersion:   "2.0.0",
		Architectures:    []string{"llama"},
		TokenizerTypes:   []string{"bpe"},
		DTypes:           []string{"fp16"},
		Operators:        []string{"Gather", "MatMul", "CustomOp", "matmul"},
		MaxContextTokens: 8192,
		MaxOperatorOpset: 13,
	}
	result, err := ResolveManifest(&m, caps)
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != ResolutionCompatible {
		t.Fatalf("custom-domain opset must not be judged against the default-domain limit: %s (%v)", result.Status, result.Reasons)
	}
}

func TestImportRejectsManifestFilenameCollision(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	content := []byte("hello")
	if err := os.WriteFile(filepath.Join(src, ModelManifestFileName), content, 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	m := validModelManifest()
	m.Artifacts = []ManifestTensorFile{{
		Name: "weights", Path: ModelManifestFileName, Digest: sha256Hex(content), Size: int64(len(content)), Format: "bin",
	}}
	if _, err := p.ImportLocalManifest(context.Background(), src, &m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024, AllowedOrigins: []string{"https://example.com"}}); err == nil {
		t.Fatal("artifact colliding with the registry manifest filename must be rejected")
	}
	if _, ok, err := p.Lookup(context.Background(), m.Model.Name); err != nil || ok {
		t.Fatalf("model published despite filename collision: ok=%v err=%v", ok, err)
	}
}

func TestImportLocalManifestPreservesInterchangeFields(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	content := []byte("hello")
	if err := os.WriteFile(filepath.Join(src, "w.bin"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	m := validInterchangeManifest()
	m.Artifacts = []ManifestTensorFile{{
		Name: "weights", Path: "w.bin", Digest: sha256Hex(content), Size: int64(len(content)), Format: "bin",
	}}
	res, err := p.ImportLocalManifest(context.Background(), src, &m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024, AllowedOrigins: []string{"https://example.com"}})
	if err != nil {
		t.Fatalf("import: %v", err)
	}
	entry, ok, err := p.Lookup(context.Background(), m.Model.Name)
	if err != nil || !ok {
		t.Fatalf("lookup ok=%v err=%v", ok, err)
	}
	if entry.Manifest != ModelManifestFileName {
		t.Fatalf("published entry manifest = %q, want %q", entry.Manifest, ModelManifestFileName)
	}
	if len(res.Manifest.TensorSchemas) != 3 || res.Manifest.Conversion == nil {
		t.Fatalf("import result lost interchange fields: %+v", res.Manifest)
	}
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(entry.Directory), entry.Manifest))
	if err != nil {
		t.Fatalf("read published manifest: %v", err)
	}
	stored, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse published manifest: %v", err)
	}
	if len(stored.TensorSchemas) != 3 || len(stored.OperatorRequirements) != 2 || stored.Conversion == nil {
		t.Fatalf("interchange fields lost through import: %+v", stored)
	}
	if stored.Revision != m.Revision || stored.Provenance.Builder != m.Provenance.Builder || stored.Artifacts[0].Digest != m.Artifacts[0].Digest {
		t.Fatalf("immutability/provenance not preserved through import: %+v", stored)
	}
	if stored.Tokenizer.SpecialTokens["eos"] != 2 || stored.License != m.License {
		t.Fatalf("tokenizer/license not preserved through import: %+v", stored.Tokenizer)
	}
}
