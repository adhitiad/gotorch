package interop

import "testing"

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
	f.Add([]byte(`{"manifest_version":1`))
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
