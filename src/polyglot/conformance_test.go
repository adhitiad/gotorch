package polyglot_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/polyglot"
	"github.com/adhitiad/gotorch/src/registry"
)

// Suite conformance T24.7: satu pintu masuk yang membuktikan rantai
// interoperabilitas penuh (artefak Python → manifest → registry →
// negosiasi → protokol → backend) dengan kasus-kasus yang sama yang
// didistribusikan di test per-paket. Test di sini adalah paket eksternal
// polyglot_test agar impor lintas-paket tidak mencemari paket leaf.

const conformanceFixtureDir = "../registry/testdata/polyglot-python"

func loadConformanceFixtureManifest(t *testing.T) *registry.ModelManifest {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(conformanceFixtureDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	manifest, err := registry.ParseModelManifest(data, registry.MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse python fixture manifest: %v", err)
	}
	return manifest
}

func conformanceCaps() registry.RuntimeCapabilities {
	return registry.RuntimeCapabilities{
		RuntimeVersion:   gotorch.Version,
		Architectures:    []string{"llama"},
		TokenizerTypes:   []string{"wordlevel-fixture"},
		DTypes:           []string{"float32"},
		Operators:        []string{"Gather", "MatMul"},
		Features:         []string{"cpu"},
		MaxContextTokens: 128,
		MaxOperatorOpset: 13,
	}
}

func TestConformanceArtifactValidationCases(t *testing.T) {
	manifest := loadConformanceFixtureManifest(t)

	// Kasus valid: fixture Python ter-parse, tervalidasi, dan ter-resolve.
	if err := manifest.Validate(); err != nil {
		t.Fatalf("fixture manifest invalid: %v", err)
	}
	result, err := registry.ResolveManifest(manifest, conformanceCaps())
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != registry.ResolutionCompatible {
		t.Fatalf("fixture resolution = %s (%v), want compatible", result.Status, result.Reasons)
	}
	if manifest.Conversion == nil || len(manifest.Conversion.DroppedFields) != 1 {
		t.Fatalf("conversion loss not reported before activation: %+v", manifest.Conversion)
	}

	// Field tak dikenal pada JSON manifest ditolak parser tertutup.
	data, err := os.ReadFile(filepath.Join(conformanceFixtureDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	injected := strings.Replace(string(data), `"license": "MIT"`, `"license": "MIT", "surprise_field": true`, 1)
	if injected == string(data) {
		t.Fatal("test setup: license field not found")
	}
	if _, err := registry.ParseModelManifest([]byte(injected), registry.MaxManifestFileBytes); err == nil {
		t.Fatal("unknown manifest field must be rejected")
	}

	// Metadata yang tidak didukung gagal eksplisit di resolusi.
	mutated := manifest.Clone()
	mutated.OperatorRequirements[0].Opset = 99
	result, err = registry.ResolveManifest(&mutated, conformanceCaps())
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != registry.ResolutionUnsupported {
		t.Fatalf("opset mutation resolution = %s, want unsupported", result.Status)
	}

	// Digest salah menggagalkan impor; tidak ada yang terpublikasi.
	root := t.TempDir()
	provider, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	badDigest := manifest.Clone()
	badDigest.Artifacts[1].Digest = "sha256:" + strings.Repeat("0", 64)
	if _, err := provider.ImportLocalManifest(context.Background(), conformanceFixtureDir, &badDigest, registry.ImportPolicy{
		MaxFiles: 10, MaxFileBytes: 1 << 20, MaxTotalBytes: 1 << 20,
	}); err == nil {
		t.Fatal("import with mismatched artifact digest must fail")
	}
	if _, ok, err := provider.Lookup(context.Background(), manifest.Model.Name); err != nil || ok {
		t.Fatalf("failed import published a model: ok=%v err=%v", ok, err)
	}
}

func TestConformanceArtifactMatchesSafetensorsContent(t *testing.T) {
	manifest := loadConformanceFixtureManifest(t)
	file, err := interop.ReadSafetensorsFile(
		filepath.Join(conformanceFixtureDir, "weights.safetensors"),
		interop.DefaultSafetensorsLimits(),
	)
	if err != nil {
		t.Fatal(err)
	}
	declared := make(map[string]registry.ManifestTensorSchema, len(manifest.TensorSchemas))
	for _, schema := range manifest.TensorSchemas {
		declared[schema.Name] = schema
	}
	names := file.Names()
	if len(names) != len(declared) {
		t.Fatalf("safetensors tensors %v != declared %v", names, declared)
	}
	for _, name := range names {
		meta, ok := file.Metadata(name)
		if !ok {
			t.Fatalf("tensor %q missing metadata", name)
		}
		schema := declared[name]
		dims := meta.Shape.Dims()
		if len(dims) != len(schema.Shape) {
			t.Fatalf("tensor %q rank: file %v manifest %v", name, dims, schema.Shape)
		}
		for i := range dims {
			if dims[i] != schema.Shape[i] {
				t.Errorf("tensor %q dim %d: file %d manifest %d", name, i, dims[i], schema.Shape[i])
			}
		}
	}
}

func TestConformanceLegacyManifestVersion(t *testing.T) {
	legacy := registry.ModelManifest{
		SchemaVersion: registry.ModelManifestSchemaVersionV1,
		Model:         registry.ModelIdentity{Name: "legacy-model"},
		Revision:      "r1",
		Artifacts: []registry.ManifestTensorFile{{
			Name: "weights", Path: "w.bin", Digest: "sha256:" + strings.Repeat("a", 64), Size: 1, Format: "bin",
		}},
		Architecture: registry.ManifestArchitecture{Name: "llama"},
		Status:       registry.ManifestStatusSupported,
	}
	if err := legacy.Validate(); err != nil {
		t.Fatalf("legacy v1 manifest must remain valid: %v", err)
	}
	withV2Field := legacy.Clone()
	withV2Field.TensorSchemas = []registry.ManifestTensorSchema{{
		Name: "w", Shape: []int64{1}, DType: "F32",
	}}
	if err := withV2Field.Validate(); err == nil {
		t.Fatal("v1 manifest carrying v2 interchange fields must be rejected")
	}
}

func TestConformanceNegotiationCases(t *testing.T) {
	baseAdv := func() polyglot.Advertisement {
		return polyglot.Advertisement{
			AdapterID:             "worker-1",
			Language:              polyglot.LanguageRust,
			ProtocolVersion:       polyglot.ProtocolVersion,
			ImplementationVersion: "1.0.0",
			Operations: []polyglot.OperationCapability{
				{Name: "tensor.matmul.f32", Level: polyglot.IntegrationOptional},
			},
		}
	}
	baseHost := func() polyglot.HostRequirements {
		return polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{"tensor.matmul.f32"},
			Fallback:           polyglot.FallbackPureGo,
		}
	}
	cases := []struct {
		name       string
		mutateAdv  func(*polyglot.Advertisement)
		mutateHost func(*polyglot.HostRequirements)
		wantStatus polyglot.NegotiationStatus
		wantReason string
	}{
		{"compatible", func(*polyglot.Advertisement) {}, func(*polyglot.HostRequirements) {}, polyglot.NegotiationCompatible, ""},
		{"protocol mismatch", func(a *polyglot.Advertisement) { a.ProtocolVersion++ }, func(*polyglot.HostRequirements) {}, polyglot.NegotiationIncompatible, polyglot.ReasonProtocolVersionMismatch},
		{"missing operation", func(*polyglot.Advertisement) {}, func(h *polyglot.HostRequirements) { h.RequiredOperations = []string{"tensor.missing"} }, polyglot.NegotiationIncompatible, polyglot.ReasonMissingOperation},
		{"go language rejected", func(a *polyglot.Advertisement) { a.Language = polyglot.LanguageGo }, func(*polyglot.HostRequirements) {}, polyglot.NegotiationIncompatible, polyglot.ReasonUnsupportedLanguage},
		{"invalid advertisement", func(a *polyglot.Advertisement) { a.ImplementationVersion = "v1" }, func(*polyglot.HostRequirements) {}, polyglot.NegotiationIncompatible, polyglot.ReasonInvalidAdvertisement},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			adv := baseAdv()
			host := baseHost()
			tc.mutateAdv(&adv)
			tc.mutateHost(&host)
			result, err := polyglot.Negotiate(adv, host)
			if err != nil {
				t.Fatalf("Negotiate: %v", err)
			}
			if result.Status != tc.wantStatus {
				t.Fatalf("status = %q, want %q (reasons %v)", result.Status, tc.wantStatus, result.Reasons)
			}
			if result.Fallback != polyglot.FallbackPureGo {
				t.Errorf("fallback must always be explicit, got %q", result.Fallback)
			}
			if tc.wantReason != "" {
				found := false
				for _, reason := range result.Reasons {
					if reason == tc.wantReason {
						found = true
					}
				}
				if !found {
					t.Errorf("reasons %v must contain %q", result.Reasons, tc.wantReason)
				}
			}
		})
	}
}
