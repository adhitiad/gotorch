package interop

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

const fuzzParserMaxBytes = 8192

func fuzzNativeSeed() []byte {
	limits := DefaultNativeLimits()
	encoded, err := MarshalNative(NativeKindState, 1, []byte{1, 2, 3}, nil, limits)
	if err != nil {
		panic(err)
	}
	return encoded
}

func FuzzParseModelCompatibilityManifest(f *testing.F) {
	f.Add([]byte(validManifestJSON))
	f.Add([]byte(`{"manifest_version":2`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		manifest, err := ParseModelCompatibilityManifest(data, DefaultManifestLimits())
		if err != nil {
			return
		}
		if err := manifest.Validate(); err != nil {
			t.Fatalf("Validate setelah parse: %v", err)
		}
		if manifest.Clone() == nil {
			t.Fatal("Clone menghasilkan nil")
		}
		_ = manifest.OperationNames()
		_ = manifest.FixturePaths()
	})
}

func FuzzParseNative(f *testing.F) {
	f.Add(fuzzNativeSeed())
	f.Add([]byte("GOTMODELM"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		file, err := ParseNative(data, DefaultNativeLimits())
		if err != nil {
			return
		}
		if err := file.Verify(); err != nil {
			t.Fatalf("Verify setelah parse: %v", err)
		}
		_ = file.Payload()
		_ = file.CustomMetadata()
		_ = file.PayloadDigest()
	})
}

func FuzzParseSafetensorsIndex(f *testing.F) {
	f.Add([]byte(validSafetensorsIndexJSON))
	f.Add([]byte(`{"weight_map":{`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		index, err := ParseSafetensorsIndex(data, DefaultSafetensorsIndexLimits())
		if err != nil {
			return
		}
		_ = index.Clone()
		_ = index.WeightNames()
		_, _ = index.ShardFor("layer.0.weight")
	})
}

func FuzzParseHuggingFaceConfig(f *testing.F) {
	f.Add([]byte(validHuggingFaceConfigJSON))
	f.Add([]byte(`{"model_type":`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		config, err := ParseHuggingFaceConfig(data, DefaultHuggingFaceLimits())
		if err != nil {
			return
		}
		if config.Clone() == nil {
			t.Fatal("Clone menghasilkan nil")
		}
	})
}

func FuzzParseHuggingFaceGeneration(f *testing.F) {
	f.Add([]byte(validHuggingFaceGenerationJSON))
	f.Add([]byte(`{"bos_token_id":`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		metadata, err := ParseHuggingFaceGeneration(data, DefaultHuggingFaceLimits())
		if err != nil {
			return
		}
		if metadata.Clone() == nil {
			t.Fatal("Clone menghasilkan nil")
		}
	})
}

func FuzzParseONNX(f *testing.F) {
	f.Add(simpleONNXModel())
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		model, err := ParseONNX(data, DefaultONNXLimits())
		if err != nil {
			return
		}
		defer model.Close()
		if err := model.Validate(); err != nil {
			t.Fatalf("Validate setelah parse: %v", err)
		}
		_ = model.InputsCopy()
		_ = model.OutputsCopy()
	})
}

func FuzzParseSafetensors(f *testing.F) {
	f.Add([]byte(nil))
	f.Add([]byte{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01})
	f.Add(make([]byte, 256))

	f.Fuzz(func(t *testing.T, data []byte) {
		if int64(len(data)) > DefaultSafetensorsLimits().MaxFileBytes {
			return
		}
		file, err := ParseSafetensors(data, DefaultSafetensorsLimits())
		if err != nil {
			return
		}
		_ = file.Names()
		_ = file.CustomMetadata()
		for _, name := range file.Names() {
			if _, err := file.Tensor(name); err != nil {
				return
			}
		}
	})
}

func FuzzValidateOperator(f *testing.F) {
	f.Add("Add", int64(7), int64(1))
	f.Add("", int64(0), int64(2))
	f.Add("UnknownOp", int64(13), int64(3))

	f.Fuzz(func(t *testing.T, name string, opset int64, value int64) {
		if err := ValidateOperator(name, opset, dtype.DType(value)); err != nil {
			return
		}
		entry, ok := LookupOperator(name, opset)
		if !ok {
			return
		}
		if err := entry.Validate(); err != nil {
			t.Fatalf("Validate operator entry: %v", err)
		}
	})
}

func FuzzValidateDType(f *testing.F) {
	f.Add("onnx", "FLOAT")
	f.Add("safetensors", "F32")
	f.Add("native", "float32")
	f.Add("huggingface", "auto")
	f.Add("", "")

	f.Fuzz(func(t *testing.T, format string, name string) {
		if err := ValidateDType(Format(format), name); err != nil {
			return
		}
		entry, ok := LookupDType(Format(format), name)
		if !ok {
			return
		}
		if err := entry.Validate(); err != nil {
			t.Fatalf("Validate dtype entry: %v", err)
		}
	})
}

func FuzzValidateHuggingFaceArchitecture(f *testing.F) {
	f.Add("llama", "LlamaForCausalLM", int64(1))
	f.Add("", "", int64(2))
	f.Add("bert", "UnknownClass", int64(3))

	f.Fuzz(func(t *testing.T, modelType, class string, value int64) {
		if _, err := ValidateHuggingFaceArchitecture(modelType, class, dtype.DType(value)); err != nil {
			return
		}
		entry, ok := LookupHuggingFaceArchitecture(modelType)
		if !ok {
			return
		}
		if err := entry.Validate(); err != nil {
			t.Fatalf("Validate architecture entry: %v", err)
		}
	})
}

func FuzzDequantizeGGMLTensor(f *testing.F) {
	f.Add([]byte{0})
	f.Add([]byte(nil))
	types := GGMLTypes()

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) == 0 || len(data) > 8192 {
			return
		}
		typ := types[int(data[0])%len(types)]
		elements := int64(len(data) - 1)
		out, err := DequantizeGGMLTensor(typ, data[1:], elements)
		if err != nil {
			return
		}
		if int64(len(out)) != elements {
			t.Fatalf("dequantized length = %d, want %d", len(out), elements)
		}
	})
}

func FuzzReadModelBundlePlan(f *testing.F) {
	f.Add([]byte("{}"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, ModelBundleManifestFile), data, 0o600); err != nil {
			t.Fatalf("write manifest seed: %v", err)
		}
		_, _, _ = ReadModelBundlePlan(dir)
	})
}

func FuzzArtifactContractParsers(f *testing.F) {
	seed, err := MarshalArtifactManifest(artifactTestManifest(), DefaultArtifactContractLimits())
	if err != nil {
		f.Fatalf("marshal seed manifest: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(`{"schema_version":1}`))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzParserMaxBytes {
			return
		}
		limits := DefaultArtifactContractLimits()
		limits.MaxManifestBytes = fuzzParserMaxBytes
		limits.MaxParserDepth = 8
		limits.MaxFiles = 16
		limits.MaxTensors = 16
		limits.MaxStringBytes = 256
		limits.MaxTotalBytes = fuzzParserMaxBytes
		_, _ = DetectArtifactHeader(data, limits)
		if manifest, err := ParseArtifactManifest(data, limits); err == nil {
			if _, err := MarshalArtifactManifest(*manifest, limits); err != nil {
				t.Fatalf("re-marshal parsed manifest: %v", err)
			}
		}
		if manifest, err := ParseCanonicalTensorManifest(data, limits); err == nil {
			if _, err := MarshalCanonicalTensorManifest(*manifest, limits); err != nil {
				t.Fatalf("re-marshal parsed tensor manifest: %v", err)
			}
		}
	})
}
