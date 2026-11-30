package interop

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func writeManifestFixture(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return manifestTestDigest(data)
}

func manifestFixtureJSON(dimension, path, digest string) string {
	return fmt.Sprintf(`{"dimension": %q, "path": %q, "digest": %q}`, dimension, path, digest)
}

func TestManifestParityFixturesCoverAllDimensions(t *testing.T) {
	dir := t.TempDir()
	configData := []byte(validHuggingFaceConfigJSON)
	configDigest := writeManifestFixture(t, dir, "config.json", configData)

	tokenizerConfigData := []byte(`{"special_tokens_map": {"bos_token": "[BOS]", "eos_token": "[EOS]"}}`)
	tokenizerDigest := writeManifestFixture(t, dir, "tokenizer_config.json", tokenizerConfigData)
	specialTokensData := []byte(`{"bos_token": "[BOS]", "eos_token": "[EOS]"}`)
	specialTokensDigest := writeManifestFixture(t, dir, "special_tokens_map.json", specialTokensData)
	vocab := []byte(`{"[BOS]": 1, "[EOS]": 2, "hello": 3}`)
	vocabDigest := writeManifestFixture(t, dir, "vocab.json", vocab)

	indexData := []byte(`{"metadata": {"total_size": 16}, "weight_map": {"layer.0.weight": "model.safetensors"}}`)
	indexDigest := writeManifestFixture(t, dir, SafetensorsIndexFileName, indexData)
	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"),
		[]SafetensorsWriteEntry{{Name: "layer.0.weight", Tensor: weight}}, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}
	weightBytes, err := os.ReadFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatalf("read shard: %v", err)
	}
	weightDigest := manifestTestDigest(weightBytes)

	dtypeData := []byte(`{"format": "safetensors", "name": "F32"}`)
	dtypeDigest := writeManifestFixture(t, dir, "dtype.json", dtypeData)

	model := builtONNXModel(t, 13)
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"h"}}); err != nil {
		t.Fatalf("AddNode Add: %v", err)
	}
	if err := model.AddNode(ONNXNode{Name: "relu", OpType: "Relu", Inputs: []string{"h"}, Outputs: []string{"y"}}); err != nil {
		t.Fatalf("AddNode Relu: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	onnxData, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	onnxDigest := writeManifestFixture(t, dir, "model.onnx", onnxData)

	fixtures := []string{
		manifestFixtureJSON("config", "config.json", configDigest),
		manifestFixtureJSON("dtype", "dtype.json", dtypeDigest),
		manifestFixtureJSON("inference", "model.onnx", onnxDigest),
		manifestFixtureJSON("tokenizer", "special_tokens_map.json", specialTokensDigest),
		manifestFixtureJSON("tokenizer", "tokenizer_config.json", tokenizerDigest),
		manifestFixtureJSON("tokenizer", "vocab.json", vocabDigest),
		manifestFixtureJSON("weights", "model.safetensors", weightDigest),
		manifestFixtureJSON("weights", SafetensorsIndexFileName, indexDigest),
	}
	content := strings.Replace(validManifestJSON,
		`"parity": {"config": false, "tokenizer": false, "weights": false, "dtype": false, "inference": false}`,
		`"parity": {"config": true, "tokenizer": true, "weights": true, "dtype": true, "inference": true}`, 1)
	content = strings.Replace(content, `"fixtures": []`, `"fixtures": [`+strings.Join(fixtures, ",")+`]`, 1)
	manifest, err := ParseModelCompatibilityManifest([]byte(content), DefaultManifestLimits())
	if err != nil {
		t.Fatalf("ParseModelCompatibilityManifest: %v", err)
	}
	limits := DefaultManifestLimits()
	if err := VerifyManifestFixtures(manifest, dir, limits); err != nil {
		t.Fatalf("VerifyManifestFixtures: %v", err)
	}

	config, err := ParseHuggingFaceConfig(configData, DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("ParseHuggingFaceConfig: %v", err)
	}
	if config.ModelType != manifest.Architecture || config.Architecture.Status != StatusExperimental {
		t.Fatalf("config parity = %q/%s", config.ModelType, config.Architecture.Status)
	}

	tokenizerConfig, err := data.FromDirectory(dir)
	if err != nil {
		t.Fatalf("tokenizer FromDirectory: %v", err)
	}
	if tokenizerConfig.VocabSize() != 3 || tokenizerConfig.SpecialTokens["bos_token"] == "" {
		t.Fatalf("tokenizer parity = %d/%v", tokenizerConfig.VocabSize(), tokenizerConfig.SpecialTokens)
	}

	index, err := ReadSafetensorsIndexFile(filepath.Join(dir, SafetensorsIndexFileName), DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatalf("ReadSafetensorsIndexFile: %v", err)
	}
	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index,
		SafetensorsLoadOptions{Expected: []string{"layer.0.weight"}, ExpectedDType: dtype.Float32}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if !diagnostics.Empty() {
		t.Fatalf("weight diagnostics = %+v", diagnostics)
	}
	value, err := state.Get("layer.0.weight")
	if err != nil {
		t.Fatalf("state.Get: %v", err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []float32{1, 2, 3, 4}) {
		t.Fatalf("weight parity = %v", values)
	}

	var dtypeFixture struct {
		Format string `json:"format"`
		Name   string `json:"name"`
	}
	if err := json.Unmarshal(dtypeData, &dtypeFixture); err != nil {
		t.Fatalf("dtype fixture: %v", err)
	}
	mapping, ok := LookupDType(Format(dtypeFixture.Format), dtypeFixture.Name)
	if !ok || mapping.DType != dtype.Float32 {
		t.Fatalf("dtype parity = %+v/%v", mapping, ok)
	}
	found := false
	for _, entry := range manifest.DTypes {
		if entry.Format == Format(dtypeFixture.Format) && entry.Name == dtypeFixture.Name {
			found = true
		}
	}
	if !found {
		t.Fatalf("manifest does not declare dtype %s/%s", dtypeFixture.Format, dtypeFixture.Name)
	}

	parsedModel, err := ParseONNX(onnxData, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer parsedModel.Close()
	declared := make(map[string]struct{}, len(manifest.Operations))
	for _, name := range manifest.OperationNames() {
		declared[name] = struct{}{}
	}
	for _, node := range parsedModel.Nodes {
		if _, ok := declared[node.OpType]; !ok {
			t.Fatalf("operation %q is not declared in manifest", node.OpType)
		}
		if node.Status != StatusExperimental {
			t.Fatalf("operation %q status = %s", node.OpType, node.Status)
		}
	}
}
