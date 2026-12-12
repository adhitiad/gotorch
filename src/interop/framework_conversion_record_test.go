package interop

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// buildFrameworkConversionFixture membuat record framework yang valid di
// direktori sementara: sumber dua berkas (meniru prefix checkpoint TF),
// keluaran SafeTensors nyata, mapping nama, dan kunci yang dilewati.
func buildFrameworkConversionFixture(t *testing.T) (FrameworkConversionRecord, string, string) {
	t.Helper()
	dir := t.TempDir()
	sourceDir := filepath.Join(dir, "source")
	if err := os.Mkdir(sourceDir, 0o700); err != nil {
		t.Fatalf("mkdir source: %v", err)
	}
	sourceFiles := []FrameworkSourceFile{}
	for _, entry := range []struct {
		name string
		data []byte
	}{
		{"model-1.data-00000-of-00001", []byte("fake-tf-checkpoint-data-for-digest-check")},
		{"model-1.index", []byte("PK-fake-tf-index-for-digest-check")},
	} {
		path := filepath.Join(sourceDir, entry.name)
		if err := os.WriteFile(path, entry.data, 0o600); err != nil {
			t.Fatalf("write source %s: %v", entry.name, err)
		}
		sourceFiles = append(sourceFiles, FrameworkSourceFile{
			Name:      entry.name,
			SizeBytes: int64(len(entry.data)),
			SHA256:    pyTorchSHA256(entry.data),
		})
	}
	outputPath := filepath.Join(dir, "weights.safetensors")

	state := nn.NewStateDict()
	defer state.Close()
	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := state.Put("model.embed", weight); err != nil {
		t.Fatalf("state.Put weight: %v", err)
	}
	bias := mustTensor(t, []float32{5, 6}, 2)
	defer bias.Close()
	if err := state.Put("model.norm", bias); err != nil {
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
	shapeByName := map[string][]int64{"model.embed": {2, 2}, "model.norm": {2}}
	tensors := make([]CanonicalTensor, 0, len(header.entries))
	for _, entry := range header.entries {
		tensors = append(tensors, CanonicalTensor{
			Name:            entry.name,
			Shape:           shapeByName[entry.name],
			DType:           "float32",
			Layout:          "contiguous",
			ByteOrder:       "little",
			StorageEncoding: "raw",
			File:            file.Name,
			ByteOffset:      safetensorsHeaderPrefixBytes + header.headerLen + entry.begin,
			ByteSize:        entry.end - entry.begin,
		})
	}
	architecture := &ArtifactArchitectureRef{ModelType: "tiny-tf"}
	files := []ArtifactFile{file}
	record := FrameworkConversionRecord{
		SchemaVersion: FrameworkConversionRecordSchemaVersion,
		RecordID:      "tiny-tf:tensorflow-2.22.0",
		Source: FrameworkConversionSource{
			Producer:        "tensorflow",
			ProducerVersion: "2.22.0",
			Dialect:         "tensorflow_checkpoint_v2",
			Files:           sourceFiles,
		},
		Output: PyTorchConversionOutput{
			Artifact:      file.Name,
			ArtifactID:    "tiny-tf",
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			SizeBytes:     info.Size(),
			SHA256:        outputDigest,
			Deterministic: true,
		},
		Converter: FrameworkConverterIdentity{
			Name:                 "tensorflow-checkpoint-converter",
			Version:              "1.0.0",
			SHA256:               pyTorchSHA256([]byte("converter")),
			License:              "MIT",
			Runtime:              PyTorchConverterRuntimePythonExternal,
			DependencyLockSHA256: pyTorchSHA256([]byte("requirements")),
			Dependencies: []PyTorchConversionDependency{
				{Name: "numpy", Version: "2.5.5"},
				{Name: "safetensors", Version: "0.7.0"},
				{Name: "tensorflow", Version: "2.22.0"},
			},
		},
		Trust: PyTorchConversionTrust{
			Level:                PyTorchConversionTrustLocal,
			OperatorAcknowledged: true,
			Environment:          PyTorchConversionEnvironmentOperatorLocal,
		},
		Parameters: FrameworkConversionParameters{
			Pathway:          PyTorchConversionAuditedExternalConverter,
			Framework:        FrameworkTensorFlow,
			FrameworkVersion: "2.22.0",
			FrameworkRuntime: true,
			MapLocation:      "cpu",
			TargetByteOrder:  "little",
			PreserveAliases:  true,
			LayoutConversion: "contiguous_copy_v1",
		},
		Budgets: DefaultPyTorchConversionBudgets(),
		Manifest: ArtifactManifest{
			SchemaVersion: ArtifactSchemaVersion,
			ArtifactID:    "tiny-tf",
			Kind:          ArtifactKindStorage,
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			Producer:      "tensorflow-checkpoint-converter",
			Files:         files,
			Architecture:  architecture,
			License:       "Apache-2.0",
		},
		TensorManifest: CanonicalTensorManifest{
			SchemaVersion: ArtifactSchemaVersion,
			ArtifactID:    "tiny-tf",
			Format:        ArtifactFormatSafetensors,
			FormatVersion: "1",
			Architecture:  architecture,
			Files:         files,
			Tensors:       tensors,
		},
		NameMappings: []FrameworkNameMapping{
			{SourceName: "model/embed", CanonicalName: "model.embed"},
			{SourceName: "model/norm", CanonicalName: "model.norm"},
		},
		SkippedKeys: []PyTorchSkippedKey{
			{Key: "_CHECKPOINTABLE_OBJECT_GRAPH", Reason: PyTorchSkippedNonTensorLeaf},
			{Key: "save_counter", Reason: PyTorchSkippedTrainingMetadata},
		},
	}
	return record, sourceDir, outputPath
}

func TestT403FrameworkRecordValidatesRoundTripsAndVerifies(t *testing.T) {
	record, sourceDir, outputPath := buildFrameworkConversionFixture(t)
	limits := DefaultArtifactContractLimits()
	if err := record.Validate(limits); err != nil {
		t.Fatalf("record should validate: %v", err)
	}
	options := DefaultFrameworkConversionVerificationOptions()
	report, err := VerifyFrameworkConversionRecord(record, sourceDir, outputPath, options)
	if err != nil {
		t.Fatalf("verify should pass: %v", err)
	}
	if report.SourceFileCount != 2 || report.TensorCount != 2 || report.MappingCount != 2 || report.SkippedKeyCount != 2 {
		t.Fatalf("unexpected report: %+v", report)
	}
	encoded, err := MarshalFrameworkConversionRecord(record, limits)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	reparsed, err := ParseFrameworkConversionRecord(encoded, limits)
	if err != nil {
		t.Fatalf("reparse: %v", err)
	}
	reencoded, err := MarshalFrameworkConversionRecord(*reparsed, limits)
	if err != nil {
		t.Fatalf("re-marshal: %v", err)
	}
	if string(encoded) != string(reencoded) {
		t.Fatalf("canonical record is not stable across marshal round trip")
	}
}

func TestT403FrameworkVerifyRejectsTamperedSourceAndOutput(t *testing.T) {
	record, sourceDir, outputPath := buildFrameworkConversionFixture(t)
	options := DefaultFrameworkConversionVerificationOptions()

	sourceFile := filepath.Join(sourceDir, record.Source.Files[0].Name)
	data, err := os.ReadFile(sourceFile)
	if err != nil {
		t.Fatalf("read source: %v", err)
	}
	data[0] ^= 0xFF
	if err := os.WriteFile(sourceFile, data, 0o600); err != nil {
		t.Fatalf("tamper source: %v", err)
	}
	if _, err := VerifyFrameworkConversionRecord(record, sourceDir, outputPath, options); err == nil {
		t.Fatalf("verify should reject tampered source")
	} else if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("tampered source error should wrap ErrInvalidArgument, got %v", err)
	}
}

func TestT403FrameworkRecordRejectsUnsafeRecords(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(record *FrameworkConversionRecord)
	}{
		{
			name: "dialect does not match framework",
			mutate: func(record *FrameworkConversionRecord) {
				record.Source.Dialect = "orbax_standard_checkpoint"
			},
		},
		{
			name: "runtime false for tensorflow",
			mutate: func(record *FrameworkConversionRecord) {
				record.Parameters.FrameworkRuntime = false
			},
		},
		{
			name: "framework dependency version mismatch",
			mutate: func(record *FrameworkConversionRecord) {
				record.Converter.Dependencies[2].Version = "2.21.0"
			},
		},
		{
			name: "missing safetensors pin",
			mutate: func(record *FrameworkConversionRecord) {
				record.Converter.Dependencies = record.Converter.Dependencies[:1]
			},
		},
		{
			name: "identity name mapping",
			mutate: func(record *FrameworkConversionRecord) {
				record.NameMappings[0].CanonicalName = record.NameMappings[0].SourceName
			},
		},
		{
			name: "mapping to undeclared tensor",
			mutate: func(record *FrameworkConversionRecord) {
				record.NameMappings[0].CanonicalName = "model.missing"
			},
		},
		{
			name: "duplicate canonical mapping",
			mutate: func(record *FrameworkConversionRecord) {
				record.NameMappings[1].CanonicalName = "model.embed"
			},
		},
		{
			name: "source path escapes directory",
			mutate: func(record *FrameworkConversionRecord) {
				record.Source.Files[0].Name = "../escape"
			},
		},
		{
			name: "source files unsorted",
			mutate: func(record *FrameworkConversionRecord) {
				record.Source.Files[0], record.Source.Files[1] = record.Source.Files[1], record.Source.Files[0]
			},
		},
		{
			name: "unknown layout conversion",
			mutate: func(record *FrameworkConversionRecord) {
				record.Parameters.LayoutConversion = "transpose_guess"
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			record, _, _ := buildFrameworkConversionFixture(t)
			tc.mutate(&record)
			if err := record.Validate(DefaultArtifactContractLimits()); err == nil {
				t.Fatalf("record should be rejected")
			}
		})
	}
}

// TestT403MLXRuntimeFalseIsTheOnlyDataOnlyPath memastikan pengecualian
// data-only hanya berlaku untuk MLX: runtime false diterima dengan dialek
// paket safetensors, tetapi runtime true tanpa pin mlx ditolak.
func TestT403MLXRuntimeFalseIsTheOnlyDataOnlyPath(t *testing.T) {
	record, _, _ := buildFrameworkConversionFixture(t)
	record.Parameters.Framework = FrameworkMLX
	record.Parameters.FrameworkVersion = "0.32.5"
	record.Parameters.FrameworkRuntime = false
	record.Source.Dialect = "mlx_safetensors_package"
	record.Source.Producer = "mlx"
	record.Source.ProducerVersion = "0.32.5"
	record.Converter.Dependencies = []PyTorchConversionDependency{
		{Name: "numpy", Version: "2.4.6"},
		{Name: "safetensors", Version: "0.7.0"},
	}
	if err := record.Validate(DefaultArtifactContractLimits()); err != nil {
		t.Fatalf("mlx data-only record should validate: %v", err)
	}
	record.Parameters.FrameworkRuntime = true
	if err := record.Validate(DefaultArtifactContractLimits()); err == nil {
		t.Fatalf("mlx runtime record without mlx pin should be rejected")
	}
}
