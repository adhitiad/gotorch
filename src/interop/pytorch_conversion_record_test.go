package interop

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

func pyTorchSHA256(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func pyTorchFileSHA256(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return pyTorchSHA256(data)
}

func buildPyTorchConversionFixture(t *testing.T) (PyTorchConversionRecord, string, string) {
	t.Helper()
	dir := t.TempDir()
	sourcePath := filepath.Join(dir, "checkpoint.pt")
	sourceData := []byte("PK\x03\x04fake-torch-archive-for-digest-check")
	if err := os.WriteFile(sourcePath, sourceData, 0o600); err != nil {
		t.Fatalf("write source: %v", err)
	}
	outputPath := filepath.Join(dir, "weights.safetensors")

	state := nn.NewStateDict()
	defer state.Close()
	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := state.Put("layer.weight", weight); err != nil {
		t.Fatalf("state.Put weight: %v", err)
	}
	bias := mustTensor(t, []float32{5, 6}, 2)
	defer bias.Close()
	if err := state.Put("layer.bias", bias); err != nil {
		t.Fatalf("state.Put bias: %v", err)
	}
	if err := WriteStateDictSafetensorsFile(outputPath, state, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteStateDictSafetensorsFile: %v", err)
	}

	header, err := readSafetensorsHeaderFile(outputPath, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("readSafetensorsHeaderFile: %v", err)
	}
	info, err := os.Stat(outputPath)
	if err != nil {
		t.Fatalf("stat output: %v", err)
	}
	outputDigest := pyTorchFileSHA256(t, outputPath)
	file := ArtifactFile{
		Name:      filepath.Base(outputPath),
		Role:      ArtifactFileRoleWeights,
		SizeBytes: info.Size(),
		SHA256:    outputDigest,
	}
	architecture := &ArtifactArchitectureRef{ModelType: "llama", Class: "LlamaForCausalLM"}
	files := []ArtifactFile{file}
	tensors := make([]CanonicalTensor, 0, len(header.entries))
	dtypeByShape := map[string]string{"layer.bias": "float32", "layer.weight": "float32"}
	shapeByShape := map[string][]int64{"layer.bias": {2}, "layer.weight": {2, 2}}
	for _, entry := range header.entries {
		tensors = append(tensors, CanonicalTensor{
			Name:            entry.name,
			Shape:           shapeByShape[entry.name],
			DType:           dtypeByShape[entry.name],
			Layout:          "contiguous",
			ByteOrder:       "little",
			StorageEncoding: "raw",
			File:            file.Name,
			ByteOffset:      safetensorsHeaderPrefixBytes + header.headerLen + entry.begin,
			ByteSize:        entry.end - entry.begin,
		})
	}
	record := PyTorchConversionRecord{
		SchemaVersion: PyTorchConversionRecordSchemaVersion,
		RecordID:      "tiny-llama:pytorch-2.12.0",
		Source: PyTorchConversionSource{
			Artifact:        filepath.Base(sourcePath),
			Producer:        "pytorch",
			ProducerVersion: "2.12.0+cpu",
			Dialect:         PyTorchSourceStateDictZip,
			SizeBytes:       int64(len(sourceData)),
			SHA256:          pyTorchSHA256(sourceData),
		},
		Output: PyTorchConversionOutput{
			Artifact:      file.Name,
			ArtifactID:    "tiny-llama",
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			SizeBytes:     info.Size(),
			SHA256:        outputDigest,
			Deterministic: true,
		},
		Converter: PyTorchConverterIdentity{
			Name:                 "pytorch-checkpoint-converter",
			Version:              "1.0.0",
			SHA256:               pyTorchSHA256([]byte("converter")),
			License:              "MIT",
			Runtime:              PyTorchConverterRuntimePythonExternal,
			DependencyLockSHA256: pyTorchSHA256([]byte("requirements")),
			Dependencies: []PyTorchConversionDependency{
				{Name: "numpy", Version: "2.4.6"},
				{Name: "safetensors", Version: "0.7.0"},
				{Name: "torch", Version: "2.12.0+cpu"},
			},
		},
		Trust: PyTorchConversionTrust{
			Level:                PyTorchConversionTrustLocal,
			OperatorAcknowledged: true,
			Environment:          PyTorchConversionEnvironmentOperatorLocal,
		},
		Parameters: PyTorchConversionParameters{
			Pathway:             PyTorchConversionAuditedExternalConverter,
			PyTorchVersion:      "2.12.0+cpu",
			MapLocation:         "cpu",
			TargetByteOrder:     "little",
			PreserveAliases:     true,
			StripOptimizerState: true,
		},
		Budgets: DefaultPyTorchConversionBudgets(),
		Manifest: ArtifactManifest{
			SchemaVersion: ArtifactSchemaVersion,
			ArtifactID:    "tiny-llama",
			Kind:          ArtifactKindStorage,
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			Producer:      "gotorch-tests",
			Files:         files,
			Architecture:  architecture,
			License:       "Apache-2.0",
			Provenance:    ArtifactProvenance{Publisher: "gotorch-tests"},
		},
		TensorManifest: CanonicalTensorManifest{
			SchemaVersion: ArtifactSchemaVersion,
			ArtifactID:    "tiny-llama",
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			Architecture:  architecture,
			Files:         files,
			Tensors:       tensors,
		},
	}
	return record, sourcePath, outputPath
}

func TestT401ConversionRecordValidatesAndRoundTrips(t *testing.T) {
	record, sourcePath, outputPath := buildPyTorchConversionFixture(t)
	if err := record.Validate(DefaultArtifactContractLimits()); err != nil {
		t.Fatalf("record should validate: %v", err)
	}
	data, err := MarshalPyTorchConversionRecord(record, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("MarshalPyTorchConversionRecord: %v", err)
	}
	second, err := MarshalPyTorchConversionRecord(record, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("second marshal: %v", err)
	}
	if !bytes.Equal(data, second) {
		t.Fatal("record marshal is not deterministic")
	}
	parsed, err := ParsePyTorchConversionRecord(data, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("ParsePyTorchConversionRecord: %v", err)
	}
	canonical, err := record.canonicalize(DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("canonicalize: %v", err)
	}
	if !reflect.DeepEqual(*parsed, canonical) {
		t.Fatalf("round trip mismatch:\nparsed  = %#v\ncanonical = %#v", *parsed, canonical)
	}

	report, err := VerifyPyTorchConversionRecord(record, sourcePath, outputPath, DefaultPyTorchConversionVerificationOptions())
	if err != nil {
		t.Fatalf("VerifyPyTorchConversionRecord: %v", err)
	}
	if !report.SourceVerified || report.TensorCount != 2 || report.OutputArtifact != "weights.safetensors" {
		t.Fatalf("report = %+v", report)
	}
}

func TestT401VerifyWithoutSourceLeavesSourceUnverified(t *testing.T) {
	record, _, outputPath := buildPyTorchConversionFixture(t)
	report, err := VerifyPyTorchConversionRecord(record, "", outputPath, DefaultPyTorchConversionVerificationOptions())
	if err != nil {
		t.Fatalf("VerifyPyTorchConversionRecord: %v", err)
	}
	if report.SourceVerified {
		t.Fatalf("source must not be verified without a path: %+v", report)
	}
}

func TestT401VerifyRejectsTamperedOrMismatchedOutput(t *testing.T) {
	record, sourcePath, outputPath := buildPyTorchConversionFixture(t)
	options := DefaultPyTorchConversionVerificationOptions()

	t.Run("tampered payload", func(t *testing.T) {
		tampered := filepath.Join(t.TempDir(), record.Output.Artifact)
		data, err := os.ReadFile(outputPath)
		if err != nil {
			t.Fatalf("read output: %v", err)
		}
		data[len(data)-1] ^= 0xFF
		if err := os.WriteFile(tampered, data, 0o600); err != nil {
			t.Fatalf("write tampered: %v", err)
		}
		if _, err := VerifyPyTorchConversionRecord(record, sourcePath, tampered, options); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("tampered output error = %v, want ErrInvalidArgument", err)
		}
	})

	t.Run("undeclared file name", func(t *testing.T) {
		renamed := filepath.Join(t.TempDir(), "other.safetensors")
		data, err := os.ReadFile(outputPath)
		if err != nil {
			t.Fatalf("read output: %v", err)
		}
		if err := os.WriteFile(renamed, data, 0o600); err != nil {
			t.Fatalf("write renamed: %v", err)
		}
		if _, err := VerifyPyTorchConversionRecord(record, sourcePath, renamed, options); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("renamed output error = %v, want ErrInvalidArgument", err)
		}
	})

	t.Run("source digest mismatch", func(t *testing.T) {
		otherSource := filepath.Join(t.TempDir(), record.Source.Artifact)
		if err := os.WriteFile(otherSource, []byte("different-bytes"), 0o600); err != nil {
			t.Fatalf("write source: %v", err)
		}
		if _, err := VerifyPyTorchConversionRecord(record, otherSource, outputPath, options); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("source mismatch error = %v, want ErrInvalidArgument", err)
		}
	})
}

func TestT401ConversionRecordRejectsUnsafeRecords(t *testing.T) {
	errResourceLimitCase := errors.New("resource limit case")
	cases := []struct {
		name   string
		mutate func(*PyTorchConversionRecord)
		want   error
	}{
		{"untrusted level", func(r *PyTorchConversionRecord) { r.Trust.Level = "untrusted" }, errs.ErrUnsupportedOperation},
		{"trust not acknowledged", func(r *PyTorchConversionRecord) { r.Trust.OperatorAcknowledged = false }, errs.ErrInvalidArgument},
		{"module object dialect", func(r *PyTorchConversionRecord) { r.Source.Dialect = PyTorchSourceModuleObject }, errs.ErrUnsupportedOperation},
		{"unknown dialect", func(r *PyTorchConversionRecord) { r.Source.Dialect = PyTorchSourceUnknown }, errs.ErrUnsupportedOperation},
		{"nondeterministic without report", func(r *PyTorchConversionRecord) { r.Output.Deterministic = false }, errs.ErrInvalidArgument},
		{"deterministic with report", func(r *PyTorchConversionRecord) { r.Output.NondeterministicMetadata = []string{"zip_mtime"} }, errs.ErrInvalidArgument},
		{"non-safetensors output", func(r *PyTorchConversionRecord) { r.Output.Format = ArtifactFormatNative }, errs.ErrUnsupportedOperation},
		{"missing converter digest", func(r *PyTorchConversionRecord) { r.Converter.SHA256 = "" }, errs.ErrInvalidArgument},
		{"unpinned torch", func(r *PyTorchConversionRecord) { r.Converter.Dependencies[2].Version = "2.11.0+cpu" }, errs.ErrInvalidArgument},
		{"missing safetensors pin", func(r *PyTorchConversionRecord) { r.Converter.Dependencies = r.Converter.Dependencies[:2] }, errs.ErrInvalidArgument},
		{"wrong pathway", func(r *PyTorchConversionRecord) { r.Parameters.Pathway = PyTorchConversionStateDictSafetensors }, errs.ErrUnsupportedOperation},
		{"gpu map location", func(r *PyTorchConversionRecord) { r.Parameters.MapLocation = "cuda" }, errs.ErrInvalidArgument},
		{"aliases not preserved", func(r *PyTorchConversionRecord) { r.Parameters.PreserveAliases = false }, errs.ErrUnsupportedOperation},
		{"optimizer state kept", func(r *PyTorchConversionRecord) { r.Parameters.StripOptimizerState = false }, errs.ErrUnsupportedOperation},
		{"manifest digest mismatch", func(r *PyTorchConversionRecord) { r.Manifest.Files[0].SHA256 = pyTorchSHA256([]byte("other")) }, errs.ErrInvalidArgument},
		{"tensor file mismatch", func(r *PyTorchConversionRecord) {
			r.TensorManifest.Files = []ArtifactFile{{Name: "other.safetensors", Role: ArtifactFileRoleWeights, SizeBytes: 1}}
		}, errs.ErrInvalidArgument},
		{"training checkpoint without skipped keys", func(r *PyTorchConversionRecord) { r.Source.Dialect = PyTorchSourceTrainingCheckpointZip }, errs.ErrInvalidArgument},
		{"skipped key with path", func(r *PyTorchConversionRecord) {
			r.SkippedKeys = []PyTorchSkippedKey{{Key: "optimizer/state", Reason: PyTorchSkippedOptimizerState}}
		}, errs.ErrInvalidArgument},
		{"unknown skip reason", func(r *PyTorchConversionRecord) {
			r.SkippedKeys = []PyTorchSkippedKey{{Key: "epoch", Reason: "free_text"}}
		}, errs.ErrInvalidArgument},
		{"alias references undeclared tensor", func(r *PyTorchConversionRecord) {
			r.Aliases = []PyTorchConversionAlias{{AliasID: "tied0", Tensors: []string{"layer.bias", "missing.weight"}}}
		}, errs.ErrInvalidArgument},
		{"budget too small", func(r *PyTorchConversionRecord) { r.Budgets.MaxOutputBytes = 8 }, errResourceLimitCase},
		{"unsupported schema", func(r *PyTorchConversionRecord) { r.SchemaVersion = 2 }, errs.ErrUnsupportedSerializationVersion},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			record, _, _ := buildPyTorchConversionFixture(t)
			tc.mutate(&record)
			err := record.Validate(DefaultArtifactContractLimits())
			if tc.want == errResourceLimitCase {
				if !IsResourceLimit(err) {
					t.Fatalf("Validate() error = %v, want a resource limit error", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("Validate() error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestT401ConversionRecordReportsSkippedKeysAndAliases(t *testing.T) {
	record, _, _ := buildPyTorchConversionFixture(t)
	record.Source.Dialect = PyTorchSourceTrainingCheckpointZip
	record.SkippedKeys = []PyTorchSkippedKey{
		{Key: "optimizer.param_groups", Reason: PyTorchSkippedOptimizerState},
		{Key: "scheduler.base_lrs", Reason: PyTorchSkippedSchedulerState},
	}
	record.Aliases = []PyTorchConversionAlias{
		{AliasID: "tied0", Tensors: []string{"layer.bias", "layer.weight"}},
	}
	if err := record.Validate(DefaultArtifactContractLimits()); err != nil {
		t.Fatalf("record with skipped keys should validate: %v", err)
	}
	data, err := MarshalPyTorchConversionRecord(record, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	parsed, err := ParsePyTorchConversionRecord(data, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(parsed.SkippedKeys) != 2 || parsed.SkippedKeys[0].Key != "optimizer.param_groups" {
		t.Fatalf("skipped keys = %+v", parsed.SkippedKeys)
	}
	if len(parsed.Aliases) != 1 || !reflect.DeepEqual(parsed.Aliases[0].Tensors, []string{"layer.bias", "layer.weight"}) {
		t.Fatalf("aliases = %+v", parsed.Aliases)
	}
}
