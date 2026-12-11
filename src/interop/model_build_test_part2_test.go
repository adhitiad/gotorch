package interop

import (
	"encoding/json"
	"os"
	"sort"
	"testing"
)

func TestManifestVocabularyDigestValidation(t *testing.T) {
	artifact := ManifestTokenizerArtifact{
		Format:           FormatHuggingFace,
		Assets:           []string{"vocab.json"},
		VocabularyDigest: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
	}
	if err := artifact.Validate(); err != nil {
		t.Fatalf("valid digest rejected: %v", err)
	}
	artifact.VocabularyDigest = "sha256:not-hex"
	if err := artifact.Validate(); err == nil {
		t.Fatal("malformed digest must be rejected")
	}
	artifact.VocabularyDigest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	if err := artifact.Validate(); err == nil {
		t.Fatal("digest without sha256 prefix must be rejected")
	}
	artifact.VocabularyDigest = ""
	if err := artifact.Validate(); err != nil {
		t.Fatalf("empty digest (undeclared) must validate: %v", err)
	}
}

func TestModelLoadManifestBuild(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)
	report := &ModelLoadReport{
		Architecture: "llama", DescriptorID: "decoder-only", DescriptorVersion: 1,
		TiedWeights: true, LoadedKeys: 23, TargetDType: "float32",
		SourceDTypes: map[string]int{"float16": 1},
	}
	manifest := ModelManifestFor(plan, report, "rev-test", []string{"vocab.json"}, []string{"model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"}, "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
	if err := manifest.Validate(); err != nil {
		t.Fatalf("manifest invalid: %v", err)
	}
	if len(manifest.WeightShards) != 2 || manifest.WeightShards[0] != "model-00001-of-00002.safetensors" {
		t.Fatalf("shards must be sorted: %v", manifest.WeightShards)
	}
	if manifest.Architecture != "llama" || manifest.Revision != "rev-test" || !manifest.TiedWeights {
		t.Fatalf("manifest fields wrong: %+v", manifest)
	}
	data, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	var roundTrip ModelLoadManifest
	if err := json.Unmarshal(data, &roundTrip); err != nil {
		t.Fatal(err)
	}
	if roundTrip.Architecture != manifest.Architecture || roundTrip.LoadedKeys != manifest.LoadedKeys {
		t.Fatalf("round trip mismatch: %+v", roundTrip)
	}
	var _ = sort.Strings
	var _ = os.Getenv
}
