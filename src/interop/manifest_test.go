package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

const validManifestJSON = `{
  "manifest_version": 2,
  "matrix_version": 2,
  "architecture": "llama",
  "status": "experimental",
  "config": {"format": "huggingface", "version": 1},
  "tokenizer": {
    "format": "huggingface",
    "assets": ["added_tokens.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]
  },
  "weights": {"format": "safetensors", "layout": "sharded", "index_version": 1},
  "dtypes": [
    {"format": "huggingface", "name": "float16"},
    {"format": "onnx", "name": "FLOAT"},
    {"format": "safetensors", "name": "F16"},
    {"format": "safetensors", "name": "F32"}
  ],
  "operations": [
    {"name": "Add", "opset": 13},
    {"name": "MatMul", "opset": 13},
    {"name": "Relu", "opset": 13}
  ],
  "parity": {"config": false, "tokenizer": false, "weights": false, "dtype": false, "inference": false},
  "fixtures": []
}`

func manifestTestDigest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func TestParseModelCompatibilityManifest(t *testing.T) {
	manifest, err := ParseModelCompatibilityManifest([]byte(validManifestJSON), DefaultManifestLimits())
	if err != nil {
		t.Fatalf("ParseModelCompatibilityManifest: %v", err)
	}
	if manifest.Version != ManifestVersion || manifest.MatrixVersion != CompatibilityMatrixVersion {
		t.Fatalf("versions = %d/%d", manifest.Version, manifest.MatrixVersion)
	}
	if manifest.Architecture != "llama" || manifest.Status != StatusExperimental {
		t.Fatalf("identity = %q/%s", manifest.Architecture, manifest.Status)
	}
	if manifest.Weights.Layout != ManifestLayoutSharded || manifest.Weights.IndexVersion != SafetensorsIndexVersion {
		t.Fatalf("weights = %+v", manifest.Weights)
	}
	if len(manifest.Tokenizer.Assets) != 4 || len(manifest.DTypes) != 4 || len(manifest.Operations) != 3 {
		t.Fatalf("counts = %d/%d/%d", len(manifest.Tokenizer.Assets), len(manifest.DTypes), len(manifest.Operations))
	}
	ops := manifest.OperationNames()
	if len(ops) != 3 || ops[0] != "Add" || ops[1] != "MatMul" || ops[2] != "Relu" {
		t.Fatalf("OperationNames = %v", ops)
	}
	if paths := manifest.FixturePaths(); len(paths) != 0 {
		t.Fatalf("FixturePaths = %v", paths)
	}
	clone := manifest.Clone()
	clone.Tokenizer.Assets[0] = "mutated"
	clone.DTypes[0].Name = "mutated"
	clone.Operations[0].Name = "mutated"
	if manifest.Tokenizer.Assets[0] != "added_tokens.json" || manifest.DTypes[0].Name != "float16" || manifest.Operations[0].Name != "Add" {
		t.Fatal("Clone did not isolate manifest slices")
	}
	if (*ModelCompatibilityManifest)(nil).Clone() != nil || (*ModelCompatibilityManifest)(nil).OperationNames() != nil ||
		(*ModelCompatibilityManifest)(nil).FixturePaths() != nil {
		t.Fatal("nil manifest accessors should return nil")
	}
	if err := (*ModelCompatibilityManifest)(nil).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Validate error = %v", err)
	}
}

func TestParseModelCompatibilityManifestRejectsMalformedInput(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    error
	}{
		{"unknown field", strings.Replace(validManifestJSON, "{", "{\"extra\": 1,", 1), errs.ErrUnsupportedOperation},
		{"duplicate field", strings.Replace(validManifestJSON, `"architecture": "llama",`, `"architecture": "llama", "architecture": "llama",`, 1), errs.ErrInvalidSerialization},
		{"trailing JSON", validManifestJSON + ` {}`, errs.ErrInvalidSerialization},
		{"truncated", `{"manifest_version": 1`, errs.ErrInvalidSerialization},
		{"bad manifest version", strings.Replace(validManifestJSON, `"manifest_version": 2`, `"manifest_version": 999`, 1), errs.ErrUnsupportedSerializationVersion},
		{"bad matrix version", strings.Replace(validManifestJSON, `"matrix_version": 2`, `"matrix_version": 1`, 1), errs.ErrUnsupportedSerializationVersion},
		{"unknown architecture", strings.Replace(validManifestJSON, `"llama"`, `"unknown-model"`, 1), errs.ErrUnsupportedOperation},
		{"planned architecture", strings.Replace(validManifestJSON, `"llama"`, `"bert"`, 1), errs.ErrInvalidArgument},
		{"supported status", strings.Replace(validManifestJSON, `"status": "experimental"`, `"status": "supported"`, 1), errs.ErrInvalidArgument},
		{"unknown status", strings.Replace(validManifestJSON, `"status": "experimental"`, `"status": "beta"`, 1), errs.ErrInvalidArgument},
		{"bad config format", strings.Replace(validManifestJSON, `"format": "huggingface", "version": 1`, `"format": "onnx", "version": 1`, 1), errs.ErrUnsupportedOperation},
		{"bad config version", strings.Replace(validManifestJSON, `"version": 1`, `"version": 2`, 1), errs.ErrUnsupportedSerializationVersion},
		{"bad tokenizer format", strings.Replace(validManifestJSON, "\"format\": \"huggingface\",\n    \"assets\"", "\"format\": \"onnx\",\n    \"assets\"", 1), errs.ErrUnsupportedOperation},
		{"missing vocab asset", strings.Replace(validManifestJSON, `, "vocab.json"`, ``, 1), errs.ErrInvalidArgument},
		{"unsorted assets", strings.Replace(validManifestJSON, `["added_tokens.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]`, `["vocab.json", "added_tokens.json"]`, 1), errs.ErrInvalidArgument},
		{"unknown asset", strings.Replace(validManifestJSON, `"vocab.json"`, `"unknown.json"`, 1), errs.ErrUnsupportedOperation},
		{"bad weights format", strings.Replace(validManifestJSON, `"format": "safetensors", "layout": "sharded"`, `"format": "native", "layout": "sharded"`, 1), errs.ErrUnsupportedOperation},
		{"bad layout", strings.Replace(validManifestJSON, `"layout": "sharded"`, `"layout": "other"`, 1), errs.ErrInvalidArgument},
		{"bad index version", strings.Replace(validManifestJSON, `"index_version": 1`, `"index_version": 2`, 1), errs.ErrUnsupportedSerializationVersion},
		{"unknown dtype", strings.Replace(validManifestJSON, `"name": "F16"`, `"name": "NOPE"`, 1), errs.ErrUnsupportedDType},
		{"unsupported dtype", strings.Replace(validManifestJSON, `"name": "float16"`, `"name": "auto"`, 1), errs.ErrUnsupportedDType},
		{"duplicate dtype", strings.Replace(validManifestJSON, `{"format": "safetensors", "name": "F32"}`, "{\"format\": \"safetensors\", \"name\": \"F32\"},\n    {\"format\": \"safetensors\", \"name\": \"F32\"}", 1), errs.ErrInvalidArgument},
		{"unknown operation", strings.Replace(validManifestJSON, `"name": "Add"`, `"name": "Foo"`, 1), errs.ErrUnsupportedOperation},
		{"duplicate operation", strings.Replace(validManifestJSON, `{"name": "MatMul", "opset": 13}`, "{\"name\": \"MatMul\", \"opset\": 13},\n    {\"name\": \"MatMul\", \"opset\": 13}", 1), errs.ErrInvalidArgument},
		{"unsupported opset", strings.Replace(validManifestJSON, `"name": "Add", "opset": 13`, `"name": "Add", "opset": 4`, 1), errs.ErrUnsupportedOperation},
		{"missing ONNX dtype", strings.Replace(validManifestJSON, "{\"format\": \"onnx\", \"name\": \"FLOAT\"},\n    ", ``, 1), errs.ErrUnsupportedDType},
		{"bad parity type", strings.Replace(validManifestJSON, `"config": false`, `"config": "false"`, 1), errs.ErrInvalidSerialization},
		{"unknown fixture dimension", strings.Replace(validManifestJSON, `"fixtures": []`, `"fixtures": [{"dimension": "unknown", "path": "x.json", "digest": "abcd"}]`, 1), errs.ErrInvalidArgument},
		{"unsafe fixture path", strings.Replace(validManifestJSON, `"fixtures": []`, `"fixtures": [{"dimension": "config", "path": "../x.json", "digest": "abcd"}]`, 1), errs.ErrInvalidArgument},
		{"bad fixture digest", strings.Replace(validManifestJSON, `"fixtures": []`, `"fixtures": [{"dimension": "config", "path": "x.json", "digest": "abcd"}]`, 1), errs.ErrInvalidSerialization},
		{"string version", strings.Replace(validManifestJSON, `"manifest_version": 2`, "\"manifest_version\": \"2\"", 1), errs.ErrInvalidSerialization},
		{"missing field", strings.Replace(validManifestJSON, "  \"fixtures\": []\n", ``, 1), errs.ErrInvalidSerialization},
		{"nested unknown field", strings.Replace(validManifestJSON, `"config": {"format": "huggingface", "version": 1}`, `"config": {"format": "huggingface", "version": 1, "secret": 1}`, 1), errs.ErrUnsupportedOperation},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseModelCompatibilityManifest([]byte(tc.content), DefaultManifestLimits())
			if err == nil {
				t.Fatal("expected error")
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestParseModelCompatibilityManifestResourceLimits(t *testing.T) {
	cases := []struct {
		name   string
		limits ManifestLimits
	}{
		{"file bytes", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxFileBytes = 10; return l }()},
		{"object fields", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxObjectFields = 2; return l }()},
		{"array items", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxArrayItems = 1; return l }()},
		{"string bytes", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxStringBytes = 4; return l }()},
		{"dtypes", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxDTypes = 2; return l }()},
		{"operations", func() ManifestLimits { l := DefaultManifestLimits(); l.MaxOperations = 1; return l }()},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseModelCompatibilityManifest([]byte(validManifestJSON), tc.limits)
			if !IsResourceLimit(err) {
				t.Fatalf("expected ResourceLimitError, got %v", err)
			}
		})
	}
	if _, err := ParseModelCompatibilityManifest([]byte(validManifestJSON), ManifestLimits{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid limits error = %v", err)
	}
}

func manifestWithConfigFixture(t *testing.T, digest string) string {
	t.Helper()
	content := strings.Replace(validManifestJSON, `"config": false`, `"config": true`, 1)
	return strings.Replace(content, `"fixtures": []`,
		fmt.Sprintf(`"fixtures": [{"dimension": "config", "path": "config.json", "digest": "%s"}]`, digest), 1)
}

func TestVerifyManifestFixtures(t *testing.T) {
	dir := t.TempDir()
	data := []byte(`{"fixture": "config"}`)
	digest := manifestTestDigest(data)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), data, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	manifest, err := ParseModelCompatibilityManifest([]byte(manifestWithConfigFixture(t, digest)), DefaultManifestLimits())
	if err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	limits := DefaultManifestLimits()
	if err := VerifyManifestFixtures(manifest, dir, limits); err != nil {
		t.Fatalf("VerifyManifestFixtures: %v", err)
	}

	badData := []byte(`{"fixture": "changed"}`)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), badData, 0o644); err != nil {
		t.Fatalf("rewrite fixture: %v", err)
	}
	if err := VerifyManifestFixtures(manifest, dir, limits); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("digest mismatch error = %v", err)
	}
	if err := os.Remove(filepath.Join(dir, "config.json")); err != nil {
		t.Fatalf("remove fixture: %v", err)
	}
	if err := VerifyManifestFixtures(manifest, dir, limits); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing fixture error = %v", err)
	}

	noParity, err := ParseModelCompatibilityManifest([]byte(validManifestJSON), DefaultManifestLimits())
	if err != nil {
		t.Fatalf("parse no-parity manifest: %v", err)
	}
	noParity.Fixtures = []ManifestFixture{{Dimension: ManifestConfig, Path: "config.json", Digest: digest}}
	if err := VerifyManifestFixtures(noParity, dir, limits); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("parity mismatch error = %v", err)
	}
	if err := VerifyManifestFixtures(nil, dir, limits); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil manifest error = %v", err)
	}
	if err := VerifyManifestFixtures(manifest, dir, ManifestLimits{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid limits error = %v", err)
	}
	if err := VerifyManifestFixtures(manifest, "", limits); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty directory error = %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), data, 0o644); err != nil {
		t.Fatalf("restore fixture: %v", err)
	}
	small := limits
	small.MaxFixtureBytes = 2
	if err := VerifyManifestFixtures(manifest, dir, small); !IsResourceLimit(err) {
		t.Fatalf("fixture limit error = %v", err)
	}
}

func TestReadModelCompatibilityManifestFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, ManifestFileName)
	if err := os.WriteFile(path, []byte(validManifestJSON), 0o644); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	manifest, err := ReadModelCompatibilityManifestFile(path, DefaultManifestLimits())
	if err != nil {
		t.Fatalf("ReadModelCompatibilityManifestFile: %v", err)
	}
	if manifest.Architecture != "llama" {
		t.Fatalf("architecture = %q", manifest.Architecture)
	}
	if _, err := ReadModelCompatibilityManifestFile(filepath.Join(dir, "missing.json"), DefaultManifestLimits()); err == nil {
		t.Fatal("missing manifest should fail")
	}
	if _, err := ReadModelCompatibilityManifestFile(path, ManifestLimits{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid limits error = %v", err)
	}
}

func TestManifestVersionConstants(t *testing.T) {
	if ManifestVersion != 2 || CompatibilityMatrixVersion != 2 {
		t.Fatalf("versions = %d/%d", ManifestVersion, CompatibilityMatrixVersion)
	}
	if len(manifestDimensions) != 5 {
		t.Fatalf("dimensions = %v", manifestDimensions)
	}
}
