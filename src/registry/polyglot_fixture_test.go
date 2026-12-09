package registry

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch"
	"github.com/adhitiad/gotorch/src/interop"
)

// Fixture pada testdata/polyglot-python dihasilkan oleh
// tools/polyglot-python-export/export_artifact.py dengan toolchain
// ter-pin (CPython 3.14.5, torch 2.12.0, safetensors 0.7.0); regenerasi
// terverifikasi menghasilkan byte yang identik dengan fixture ter-check-in.
// Test ini adalah jalur konsumsi Go murni: tidak ada interpreter
// Python, subprocess, atau deserialisasi objek Python yang terlibat.

const polyglotFixtureDir = "testdata/polyglot-python"

func loadPythonFixtureManifest(t *testing.T) *ModelManifest {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(polyglotFixtureDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	manifest, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse python-produced manifest: %v", err)
	}
	return manifest
}

func fixtureFloat32Values(t *testing.T, data []byte) []float32 {
	t.Helper()
	if len(data)%4 != 0 {
		t.Fatalf("safetensors payload %d bytes is not float32 aligned", len(data))
	}
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out
}

func TestPythonFixtureTokenizerUsesCanonicalLF(t *testing.T) {
	manifest := loadPythonFixtureManifest(t)
	var tokenizerArtifact *ManifestTensorFile
	for index := range manifest.Artifacts {
		if manifest.Artifacts[index].Role == "tokenizer" {
			tokenizerArtifact = &manifest.Artifacts[index]
			break
		}
	}
	if tokenizerArtifact == nil {
		t.Fatal("manifest does not declare a tokenizer artifact")
	}
	data, err := os.ReadFile(filepath.Join(polyglotFixtureDir, tokenizerArtifact.Path))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("\r\n")) {
		t.Fatal("tokenizer fixture must use canonical LF line endings; CRLF changes its declared digest and size")
	}
	if int64(len(data)) != tokenizerArtifact.Size {
		t.Fatalf("tokenizer size = %d, manifest declares %d", len(data), tokenizerArtifact.Size)
	}
}

func TestPythonFixtureManifestValidatesAndReportsConversionLoss(t *testing.T) {
	manifest := loadPythonFixtureManifest(t)
	if err := manifest.Validate(); err != nil {
		t.Fatalf("python-produced manifest rejected: %v", err)
	}
	if manifest.SchemaVersion != ModelManifestSchemaVersion {
		t.Errorf("fixture schema = %d, want current %d", manifest.SchemaVersion, ModelManifestSchemaVersion)
	}
	// Kehilangan konversi harus terlihat dari manifest sebelum aktivasi:
	// exporter Python membuang optimizer_state dan melaporkannya.
	if manifest.Conversion == nil {
		t.Fatal("fixture manifest must carry a conversion report")
	}
	if len(manifest.Conversion.DroppedFields) != 1 || manifest.Conversion.DroppedFields[0] != "optimizer_state" {
		t.Errorf("dropped fields = %v, want [optimizer_state]", manifest.Conversion.DroppedFields)
	}
	if manifest.Conversion.SourceFormat != "torch-state-dict" || manifest.Conversion.TargetFormat != "safetensors" {
		t.Errorf("conversion formats = %s -> %s", manifest.Conversion.SourceFormat, manifest.Conversion.TargetFormat)
	}
	if manifest.Tokenizer.SpecialTokens["<eos>"] != 1 || manifest.Tokenizer.VocabularySize != 8 {
		t.Errorf("tokenizer interchange metadata mismatch: %+v", manifest.Tokenizer)
	}
	if len(manifest.OperatorRequirements) != 2 || manifest.OperatorRequirements[1].Opset != 13 {
		t.Errorf("operator requirements mismatch: %+v", manifest.OperatorRequirements)
	}
}

func TestPythonFixtureWeightsMatchDeclaredSchemasNumerically(t *testing.T) {
	manifest := loadPythonFixtureManifest(t)
	file, err := interop.ReadSafetensorsFile(filepath.Join(polyglotFixtureDir, "weights.safetensors"), interop.DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("read python-produced safetensors: %v", err)
	}
	declared := make(map[string]ManifestTensorSchema, len(manifest.TensorSchemas))
	for _, schema := range manifest.TensorSchemas {
		declared[schema.Name] = schema
	}
	names := file.Names()
	if len(names) != len(declared) {
		t.Fatalf("safetensors tensors %v != declared schemas %v", names, declared)
	}
	for _, name := range names {
		schema, ok := declared[name]
		if !ok {
			t.Fatalf("tensor %q present in file but not declared in manifest", name)
		}
		meta, ok := file.Metadata(name)
		if !ok {
			t.Fatalf("tensor %q missing metadata", name)
		}
		if meta.DType.String() != "float32" || schema.DType != "F32" {
			t.Errorf("tensor %q dtype: file=%s manifest=%s", name, meta.DType, schema.DType)
		}
		shape := meta.Shape.Dims()
		if len(shape) != len(schema.Shape) {
			t.Fatalf("tensor %q rank mismatch: file %v manifest %v", name, shape, schema.Shape)
		}
		for i := range shape {
			if shape[i] != schema.Shape[i] {
				t.Errorf("tensor %q dim %d: file %d manifest %d", name, i, shape[i], schema.Shape[i])
			}
		}
	}

	embedBytes, err := file.Bytes("model.embed_tokens.weight")
	if err != nil {
		t.Fatal(err)
	}
	wantEmbed := []float32{0, 0.5, 1, 1.5, 2, 2.5, -1, -0.5, 0.25, 3, 3.5, 4}
	gotEmbed := fixtureFloat32Values(t, embedBytes)
	if len(gotEmbed) != len(wantEmbed) {
		t.Fatalf("embed values = %v, want %v", gotEmbed, wantEmbed)
	}
	for i := range wantEmbed {
		if gotEmbed[i] != wantEmbed[i] {
			t.Errorf("embed[%d] = %v, want exact %v (binary-exact fixture constants)", i, gotEmbed[i], wantEmbed[i])
		}
	}
	normBytes, err := file.Bytes("model.norm.weight")
	if err != nil {
		t.Fatal(err)
	}
	wantNorm := []float32{1, 0.5, 0.25}
	gotNorm := fixtureFloat32Values(t, normBytes)
	for i := range wantNorm {
		if gotNorm[i] != wantNorm[i] {
			t.Errorf("norm[%d] = %v, want exact %v", i, gotNorm[i], wantNorm[i])
		}
	}
}

func TestPythonFixtureResolvesAndRejectsUnsupportedMutations(t *testing.T) {
	manifest := loadPythonFixtureManifest(t)
	// Fixture menyatakan versi rilis inti; pada pohon development
	// gotorch.Version berbentuk "<core>-dev" dan inti yang sama adalah
	// runtime yang dimaksud (lihat docs/release/VERSIONING.md).
	runtimeVersion := strings.SplitN(gotorch.Version, "-", 2)[0]
	caps := RuntimeCapabilities{
		RuntimeVersion:   runtimeVersion,
		Architectures:    []string{"llama"},
		TokenizerTypes:   []string{"wordlevel-fixture"},
		DTypes:           []string{"float32"},
		Operators:        []string{"Gather", "MatMul"},
		Features:         []string{"cpu"},
		MaxContextTokens: 128,
		MaxOperatorOpset: 13,
	}
	result, err := ResolveManifest(manifest, caps)
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != ResolutionCompatible {
		t.Fatalf("python fixture resolution = %s (%v), want compatible", result.Status, result.Reasons)
	}
	if manifest.Runtime.MinRuntimeVersion != runtimeVersion {
		t.Fatalf("fixture minimum runtime = %q, want current runtime %q", manifest.Runtime.MinRuntimeVersion, runtimeVersion)
	}

	// A runtime older than the fixture's declared minimum must not be
	// accepted. This guards against tests that use an artificial newer
	// runtime and accidentally hide a release compatibility mismatch.
	olderCaps := caps
	olderCaps.RuntimeVersion = "0.2.4"
	olderResult, err := ResolveManifest(manifest, olderCaps)
	if err != nil {
		t.Fatal(err)
	}
	wantRuntimeReason := "runtime version too old: need >= " + runtimeVersion
	if olderResult.Status != ResolutionUnsupported || len(olderResult.Reasons) != 1 || olderResult.Reasons[0] != wantRuntimeReason {
		t.Fatalf("older runtime resolution = %+v, want unsupported with reason %q", olderResult, wantRuntimeReason)
	}

	mutated := manifest.Clone()
	mutated.OperatorRequirements[0].Opset = 99
	result, err = ResolveManifest(&mutated, caps)
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != ResolutionUnsupported {
		t.Fatalf("opset-99 mutation resolution = %s, want unsupported (explicit failure)", result.Status)
	}

	mutated = manifest.Clone()
	mutated.Tokenizer.SpecialTokens["<eos>"] = 9999
	if err := mutated.Validate(); err == nil {
		t.Fatal("special token outside declared vocabulary must fail validation")
	}

	mutated = manifest.Clone()
	mutated.TensorSchemas[0].Shape = []int64{4, -3}
	if err := mutated.Validate(); err == nil {
		t.Fatal("negative declared dimension must fail validation")
	}
}

func TestPythonFixtureImportsThroughRegistry(t *testing.T) {
	manifest := loadPythonFixtureManifest(t)
	root := t.TempDir()
	provider, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	res, err := provider.ImportLocalManifest(context.Background(), polyglotFixtureDir, manifest, ImportPolicy{
		MaxFiles: 10, MaxFileBytes: 1 << 20, MaxTotalBytes: 1 << 20,
	})
	if err != nil {
		t.Fatalf("import python fixture: %v", err)
	}
	if res.Manifest.Conversion == nil || len(res.Manifest.Conversion.DroppedFields) != 1 {
		t.Fatalf("conversion report lost through import: %+v", res.Manifest.Conversion)
	}
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(res.Entry.Directory), res.Entry.Manifest))
	if err != nil {
		t.Fatalf("read published registry manifest: %v", err)
	}
	stored, err := ParseModelManifest(data, MaxManifestFileBytes)
	if err != nil {
		t.Fatalf("parse published manifest: %v", err)
	}
	if stored.Revision != manifest.Revision || len(stored.TensorSchemas) != 2 {
		t.Fatalf("published manifest mismatch: revision=%q schemas=%d", stored.Revision, len(stored.TensorSchemas))
	}
}
