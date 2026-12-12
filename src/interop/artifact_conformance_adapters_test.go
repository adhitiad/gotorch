package interop

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustFloat32TensorValues(t *testing.T, value *tensor.Tensor) []float32 {
	t.Helper()
	if value == nil {
		t.Fatal("tensor is nil")
	}
	meta, err := value.Metadata()
	if err != nil {
		t.Fatalf("tensor metadata: %v", err)
	}
	if meta.DType() != dtype.Float32 {
		t.Fatalf("tensor dtype = %s, want float32", meta.DType())
	}
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("tensor.Read[float32]: %v", err)
	}
	return values
}

func requireFloat32Tensor(t *testing.T, got *tensor.Tensor, wantShape []int64, wantValues []float32) {
	t.Helper()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatalf("tensor metadata: %v", err)
	}
	dims := meta.Shape().Dims()
	if len(dims) != len(wantShape) {
		t.Fatalf("tensor shape = %v, want %v", dims, wantShape)
	}
	for i := range wantShape {
		if dims[i] != wantShape[i] {
			t.Fatalf("tensor shape = %v, want %v", dims, wantShape)
		}
	}
	values := mustFloat32TensorValues(t, got)
	if len(values) != len(wantValues) {
		t.Fatalf("tensor values = %v, want %v", values, wantValues)
	}
	for i := range wantValues {
		if values[i] != wantValues[i] {
			t.Fatalf("tensor values = %v, want %v", values, wantValues)
		}
	}
}

func writeTruncatedCopy(t *testing.T, source string, destination string) {
	t.Helper()
	data, err := os.ReadFile(source)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) == 0 {
		t.Fatalf("source fixture %q is empty", source)
	}
	if err := os.WriteFile(destination, data[:len(data)-1], 0o600); err != nil {
		t.Fatal(err)
	}
}

func buildONNXConformanceFixture(t *testing.T, path string) {
	t.Helper()
	model, err := NewONNXModel(8, 13, "conformance-add")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	defer model.Close()
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
		t.Fatalf("AddInput: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}, Attributes: map[string]ONNXAttribute{}}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func artifactConformanceCases(t *testing.T) []artifactConformanceCase {
	t.Helper()
	dir := t.TempDir()

	safetensorsPath := filepath.Join(dir, "model.safetensors")
	writeArtifactAdapterSafetensors(t, safetensorsPath)
	safetensorsMalformed := filepath.Join(dir, "truncated.safetensors")
	writeTruncatedCopy(t, safetensorsPath, safetensorsMalformed)
	safetensorsAdapter, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}

	ggufPath := filepath.Join(dir, "model.gguf")
	ggufData := buildGGUF(t, 3, ggufTestTensors(), nil)
	if err := os.WriteFile(ggufPath, ggufData, 0o600); err != nil {
		t.Fatal(err)
	}
	ggufMalformed := filepath.Join(dir, "truncated.gguf")
	if err := os.WriteFile(ggufMalformed, ggufData[:len(ggufData)-1], 0o600); err != nil {
		t.Fatal(err)
	}
	ggufAdapter, err := NewDefaultGGUFArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}

	nativePath := filepath.Join(dir, "model.native")
	state := nativeState(t)
	defer state.Close()
	if err := WriteNativeStateFile(nativePath, state, map[string]string{"source": "conformance"}, DefaultNativeLimits()); err != nil {
		t.Fatalf("WriteNativeStateFile: %v", err)
	}
	nativeMalformed := filepath.Join(dir, "truncated.native")
	writeTruncatedCopy(t, nativePath, nativeMalformed)
	nativeAdapter, err := NewDefaultNativeArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}

	onnxPath := filepath.Join(dir, "model.onnx")
	buildONNXConformanceFixture(t, onnxPath)
	onnxMalformed := filepath.Join(dir, "malformed.onnx")
	if err := os.WriteFile(onnxMalformed, []byte("not a protobuf model"), 0o600); err != nil {
		t.Fatal(err)
	}
	onnxAdapter, err := NewDefaultONNXArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}

	return []artifactConformanceCase{
		{
			Name:        "SafeTensors",
			Adapter:     safetensorsAdapter,
			Valid:       ArtifactLocator{Path: safetensorsPath},
			Malformed:   ArtifactLocator{Path: safetensorsMalformed},
			WantKind:    ArtifactKindStorage,
			WantVersion: 1,
			TensorName:  "a.weight",
			VerifyTensor: func(t *testing.T, got *tensor.Tensor) {
				requireFloat32Tensor(t, got, []int64{2, 2}, []float32{1, 2, 3, 4})
			},
			Cycles: 3,
		},
		{
			Name:        "GGUF",
			Adapter:     ggufAdapter,
			Valid:       ArtifactLocator{Path: ggufPath},
			Malformed:   ArtifactLocator{Path: ggufMalformed},
			WantKind:    ArtifactKindStorage,
			WantVersion: 3,
			TensorName:  "a.f32",
			VerifyTensor: func(t *testing.T, got *tensor.Tensor) {
				// GGUF menyimpan [3,2] dengan sumbu tercepat pertama; bentuk
				// logis Go adalah [2,3] dengan urutan flat yang sama.
				requireFloat32Tensor(t, got, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
			},
			Cycles: 3,
		},
		{
			Name:        "Native",
			Adapter:     nativeAdapter,
			Valid:       ArtifactLocator{Path: nativePath},
			Malformed:   ArtifactLocator{Path: nativeMalformed},
			WantKind:    ArtifactKindStorage,
			WantVersion: 1,
			TensorName:  "weight",
			VerifyTensor: func(t *testing.T, got *tensor.Tensor) {
				requireFloat32Tensor(t, got, []int64{3}, []float32{1.5, -2, 3})
			},
			Cycles: 3,
		},
		{
			Name:      "ONNX",
			Adapter:   onnxAdapter,
			Valid:     ArtifactLocator{Path: onnxPath, FormatOverride: ArtifactFormatONNX},
			Malformed: ArtifactLocator{Path: onnxMalformed, FormatOverride: ArtifactFormatONNX},
			WantKind:  ArtifactKindGraph,
			VerifyGraph: func(t *testing.T, model *ONNXModel) {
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
			},
			Cycles: 3,
		},
	}
}

func TestArtifactAdapterConformance(t *testing.T) {
	for _, tc := range artifactConformanceCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			runArtifactAdapterConformance(t, tc)
		})
	}
}

func TestGGUFArtifactAdapterRejectsOversizedCanonicalDimension(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "wide.gguf")
	data := buildGGUF(t, 3, []ggufTestTensor{{name: "wide", dims: []uint64{2048}, typ: GGMLTypeF32, payload: ggufF32Payload(make([]float32, 2048)...)}}, nil)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	contract := DefaultArtifactContractLimits()
	contract.MaxDimension = 1024
	adapter, err := NewGGUFArtifactAdapter(contract, DefaultGGUFLimits())
	if err != nil {
		t.Fatal(err)
	}
	registry := NewArtifactAdapterRegistry()
	if err := registry.Register(adapter); err != nil {
		t.Fatal(err)
	}
	if _, err := InspectArtifact(t.Context(), registry, ArtifactLocator{Path: path}, adapter.Limits()); !IsResourceLimit(err) {
		t.Fatalf("oversized GGUF dimension error = %v, want ResourceLimitError", err)
	}
}

func TestONNXArtifactAdapterRejectsExternalDataDeclaration(t *testing.T) {
	limits := DefaultONNXLimits()
	limits.AllowExternalData = true
	if _, err := NewONNXArtifactAdapter(DefaultArtifactContractLimits(), limits); err == nil {
		t.Fatal("ONNX adapter accepted external-data limits, want explicit rejection")
	}
}
