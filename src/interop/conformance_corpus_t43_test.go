package interop

import (
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT43CorpusAdapterConformance menjalankan harness lifecycle/security
// TASK_38 (runArtifactAdapterConformance) terhadap pasangan fixture
// valid+negatif dari korpus T43.1 untuk SETIAP adapter yang terdaftar di
// registry default. Berbeda dengan TestArtifactAdapterConformance yang
// memakai fixture ad-hoc di direktori temp, kasus di sini memakai byte
// terpin korpus sehingga bukti conformance tertaut ke revisi fixture yang
// sama dengan matriks kompatibilitas.
func TestT43CorpusAdapterConformance(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	corpus := InteropFixtureCorpus()
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatalf("NewDefaultArtifactAdapterRegistry: %v", err)
	}
	locatorFor := func(id string) ArtifactLocator {
		record := fixtureCorpusRecordByID(t, corpus, id)
		full := filepath.Join(root, filepath.FromSlash(record.Entry))
		return ArtifactLocator{Path: full, FormatOverride: fixtureCorpusFormatOverride(record.Format)}
	}
	specs := []struct {
		format      ArtifactFormatID
		validID     string
		malformedID string
		wantVersion int64
		tensorName  string
		wantShape   []int64
		wantValues  []float32
		verifyGraph bool
	}{
		{ArtifactFormatSafetensors, "safetensors/single-f32", "safetensors/truncated", 1, "a.weight", []int64{2, 2}, []float32{1, 2, 3, 4}, false},
		{ArtifactFormatGGUF, "gguf/tiny-v3", "gguf/truncated", 3, "weight", []int64{2, 2}, []float32{1, 2, 3, 4}, false},
		{ArtifactFormatNative, "native/tiny-state", "native/digest-mismatch", 1, "weight", []int64{3}, []float32{1.5, -2, 3}, false},
		{ArtifactFormatNPY, "npy/tiny-f32-v1", "npy/object-dtype", 1, "tiny-f32-v1", []int64{2}, []float32{1, 2}, false},
		{ArtifactFormatNPZ, "npz/tiny-two-arrays", "npz/lying-uncompressed-size", 1, "a.weight", []int64{2}, []float32{1, 2}, false},
		{ArtifactFormatRawManifest, "raw/tiny", "raw/path-traversal", 1, "a.weight", []int64{2}, []float32{1, 2}, false},
		{ArtifactFormatONNX, "onnx/tiny-add", "onnx/malformed", 0, "", nil, nil, true},
	}
	registered := registry.Formats()
	if len(registered) != len(specs) {
		t.Fatalf("registered formats = %v, conformance specs cover %d formats", registered, len(specs))
	}
	covered := make(map[ArtifactFormatID]struct{}, len(specs))
	for _, spec := range specs {
		spec := spec
		covered[spec.format] = struct{}{}
		t.Run(string(spec.format), func(t *testing.T) {
			version := spec.wantVersion
			rng, ok := ArtifactFormatVersionRange(spec.format)
			if !ok {
				t.Fatalf("format %q has no known version range", spec.format)
			}
			if version == 0 {
				version = rng.Min
			}
			adapter, err := registry.Lookup(spec.format, version)
			if err != nil {
				t.Fatalf("registry lookup %s@%d: %v", spec.format, version, err)
			}
			tc := artifactConformanceCase{
				Name:        "corpus-" + string(spec.format),
				Adapter:     adapter,
				Valid:       locatorFor(spec.validID),
				Malformed:   locatorFor(spec.malformedID),
				WantVersion: spec.wantVersion,
				TensorName:  spec.tensorName,
				Cycles:      3,
			}
			if spec.verifyGraph {
				tc.WantKind = ArtifactKindGraph
				tc.VerifyGraph = func(t *testing.T, model *ONNXModel) {
					if model.IRVersion != 8 {
						t.Fatalf("graph IR version = %d, want 8", model.IRVersion)
					}
					if opset := model.Opsets[""]; opset != 13 {
						t.Fatalf("graph opset = %d, want 13", opset)
					}
					nodes := model.NodesCopy()
					if len(nodes) != 1 || nodes[0].OpType != "Add" {
						t.Fatalf("graph nodes = %+v, want one Add node", nodes)
					}
					initializer, err := model.Initializer("w")
					if err != nil {
						t.Fatalf("graph initializer w: %v", err)
					}
					defer initializer.Close()
					requireFloat32Tensor(t, initializer, []int64{2, 2}, []float32{1, 2, 3, 4})
				}
			} else {
				tc.WantKind = ArtifactKindStorage
				tc.VerifyTensor = func(t *testing.T, got *tensor.Tensor) {
					requireFloat32Tensor(t, got, spec.wantShape, spec.wantValues)
				}
			}
			runArtifactAdapterConformance(t, tc)
		})
	}
	for _, format := range registered {
		if _, ok := covered[format]; !ok {
			t.Fatalf("registered format %q has no corpus conformance spec", format)
		}
	}
}
