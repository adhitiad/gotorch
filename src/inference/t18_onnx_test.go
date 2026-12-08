package inference

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// --- minimal ONNX protobuf builders (mirrors src/interop/onnx_testhelpers_test.go) ---

func t18pbVarint(value uint64) []byte {
	buf := make([]byte, 0, 10)
	for value >= 0x80 {
		buf = append(buf, byte(value)|0x80)
		value >>= 7
	}
	return append(buf, byte(value))
}

func t18pbVarintField(field int, value uint64) []byte {
	buf := t18pbVarint(uint64(field<<3) | 0) // wire varint = 0
	return append(buf, t18pbVarint(value)...)
}

func t18pbBytes(field int, value []byte) []byte {
	buf := t18pbVarint(uint64(field<<3) | 2) // wire bytes = 2
	buf = append(buf, t18pbVarint(uint64(len(value)))...)
	return append(buf, value...)
}

func t18pbString(field int, value string) []byte {
	return t18pbBytes(field, []byte(value))
}

func t18pbMessage(field int, value []byte) []byte { return t18pbBytes(field, value) }

func t18pbFixed32(field int, value float32) []byte {
	buf := []byte{byte(field<<3) | 5} // wire 32-bit = 5
	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], math.Float32bits(value))
	return append(buf, raw[:]...)
}

func t18onnxTypeProto(elemType uint64, dims ...int64) []byte {
	// tensor_type = { elem_type (varint, field 1), shape (message, field 2) }
	tensorType := t18pbVarintField(1, elemType)
	if len(dims) > 0 {
		dimMsg := make([]byte, 0)
		for _, dim := range dims {
			dimMsg = append(dimMsg, t18pbMessage(1, t18pbVarintField(1, uint64(dim)))...)
		}
		tensorType = append(tensorType, t18pbMessage(2, dimMsg)...)
	}
	return t18pbMessage(1, tensorType)
}

func t18onnxValueInfo(name string, elemType uint64, dims ...int64) []byte {
	value := t18pbString(1, name)
	return append(value, t18pbMessage(2, t18onnxTypeProto(elemType, dims...))...)
}

func t18onnxRawInitializer(name string, dims []int64, elemType uint64, raw []byte) []byte {
	value := make([]byte, 0)
	for _, dim := range dims {
		value = append(value, t18pbVarintField(1, uint64(dim))...)
	}
	value = append(value, t18pbVarintField(2, elemType)...)
	value = append(value, t18pbString(4, name)...)
	return append(value, t18pbBytes(5, raw)...)
}

func t18onnxNode(name, op string, inputs, outputs []string) []byte {
	return t18onnxNodeWithAttrs(name, op, inputs, outputs, nil)
}

func t18onnxNodeWithAttrs(name, op string, inputs, outputs []string, attributes [][]byte) []byte {
	value := t18pbString(1, name)
	for _, input := range inputs {
		value = append(value, t18pbString(2, input)...)
	}
	for _, output := range outputs {
		value = append(value, t18pbString(3, output)...)
	}
	value = append(value, t18pbString(5, op)...)
	for _, attribute := range attributes {
		value = append(value, t18pbMessage(6, attribute)...)
	}
	return value
}

func t18onnxGraph(inputs, outputs, nodes, initializers [][]byte) []byte {
	graph := t18pbString(2, "graph")
	for _, node := range nodes {
		graph = append(graph, t18pbMessage(1, node)...)
	}
	for _, initializer := range initializers {
		graph = append(graph, t18pbMessage(5, initializer)...)
	}
	for _, input := range inputs {
		graph = append(graph, t18pbMessage(11, input)...)
	}
	for _, output := range outputs {
		graph = append(graph, t18pbMessage(12, output)...)
	}
	return graph
}

func t18onnxModelBytes(irVersion, opset int64, graph []byte) []byte {
	model := t18pbVarintField(1, uint64(irVersion))
	opsetImport := append(t18pbString(1, ""), t18pbVarintField(2, uint64(opset))...)
	model = append(model, t18pbMessage(2, opsetImport)...)
	return append(model, t18pbMessage(7, graph)...)
}

func t18float32Raw(values ...float32) []byte {
	raw := make([]byte, 4*len(values))
	for i, value := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	return raw
}

// buildT18QDQModelONNX membangun berkas ONNX minimal dengan subgraf QDQ
// (QuantizeLinear → DequantizeLinear) yang dapat dieksekusi oleh registry
// TASK_14. Model: x(F32) -> QuantizeLinear -> xq(UINT8) ->
// DequantizeLinear -> y(F32).
func buildT18QDQModelONNX(t *testing.T) []byte {
	t.Helper()

	// ONNX type codes: Float32=1, Uint8=2, Int8=3.
	const (
		onnxFloat32 = 1
		onnxUint8   = 2
		onnxInt8    = 3
	)

	// Initializers: scale (F32 scalar), zero_point (Int8 scalar).
	scaleRaw := t18float32Raw(0.1)
	zpRaw := []byte{0}

	scaleInit := t18onnxRawInitializer("scale", nil, onnxFloat32, scaleRaw)
	zpInit := t18onnxRawInitializer("zero_point", nil, onnxInt8, zpRaw)

	// Attribute "axis" = 0 (int). Attribute structure: name(field1), value(field3 for int), kind(field20).
	axisAttr := t18pbString(1, "axis")
	axisAttr = append(axisAttr, t18pbVarintField(3, 0)...)  // int value = 0
	axisAttr = append(axisAttr, t18pbVarintField(20, 2)...) // kind = 2 (int)

	graph := t18onnxGraph(
		[][]byte{t18onnxValueInfo("x", onnxFloat32, 4)},
		[][]byte{t18onnxValueInfo("y", onnxFloat32, 4)},
		[][]byte{
			t18onnxNodeWithAttrs("quantize", "QuantizeLinear",
				[]string{"x", "scale", "zero_point"}, []string{"xq"},
				[][]byte{axisAttr}),
			t18onnxNodeWithAttrs("dequantize", "DequantizeLinear",
				[]string{"xq", "scale", "zero_point"}, []string{"y"},
				[][]byte{axisAttr}),
		},
		[][]byte{scaleInit, zpInit},
	)
	data := t18onnxModelBytes(8, 13, graph)
	return data
}

// buildT18ONNXArtifact membangun ModelArtifact dari fixture ONNX QDQ terpin.
func buildT18ONNXArtifact(t *testing.T) (*ModelArtifact, []byte) {
	t.Helper()
	data := buildT18QDQModelONNX(t)
	model, err := interop.ParseONNX(data, interop.DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	tensorInfos := make([]TensorInfo, 0, len(model.Inputs)+len(model.InitializerNames())+len(model.Outputs))
	seen := make(map[string]bool)
	add := func(name, dt, qt string, dims []int64, byteSize int64) {
		if seen[name] {
			return
		}
		seen[name] = true
		tensorInfos = append(tensorInfos, TensorInfo{
			Name:       name,
			DType:      dt,
			Dimensions: append([]int64(nil), dims...),
			ByteSize:   byteSize,
			QuantType:  qt,
		})
	}
	for _, info := range model.Inputs {
		add(info.Name, "F32", "none", info.Shape, 0)
	}
	for _, name := range model.InitializerNames() {
		add(name, "UINT8", "onnx_qdq_uint8", nil, 0)
	}
	for _, info := range model.Outputs {
		add(info.Name, "F32", "none", info.Shape, 0)
	}
	art := &ModelArtifact{
		Format:      ModelFormatONNX,
		Path:        "t18.onnx",
		Revision:    "t18-onnx-rev-0001",
		TensorInfos: tensorInfos,
		Limits: ModelLimits{
			MaxInFlight:          4,
			MaxQueue:             8,
			MemoryLimitBytes:     64 << 20,
			WorkspaceBytesPerRun: 1 << 20,
		},
	}
	return art, data
}

// writeTempONNX menulis fixture ONNX ke berkas tmp dan mengembalikan jalurnya.
func writeTempONNX(t *testing.T, data []byte) string {
	t.Helper()
	tmpFile, err := os.CreateTemp("", "t18-onnx-*.onnx")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	if _, err := tmpFile.Write(data); err != nil {
		tmpFile.Close()
		os.Remove(tmpFile.Name())
		t.Fatalf("Write: %v", err)
	}
	if err := tmpFile.Close(); err != nil {
		os.Remove(tmpFile.Name())
		t.Fatalf("Close: %v", err)
	}
	t.Cleanup(func() { os.Remove(tmpFile.Name()) })
	return tmpFile.Name()
}

// TestT18ONNXParseVerify menguji parse dan verifikasi model ONNX QDQ (T18.0/P22-001).
func TestT18ONNXParseVerify(t *testing.T) {
	data := buildT18QDQModelONNX(t)
	model, err := interop.ParseONNX(data, interop.DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	if len(model.Inputs) != 1 || model.Inputs[0].Name != "x" {
		t.Fatalf("unexpected inputs: %+v", model.Inputs)
	}
	if len(model.Outputs) != 1 || model.Outputs[0].Name != "y" {
		t.Fatalf("unexpected outputs: %+v", model.Outputs)
	}
	if len(model.Nodes) != 2 {
		t.Fatalf("expected 2 QDQ nodes, got %d", len(model.Nodes))
	}
	if model.Nodes[0].OpType != "QuantizeLinear" || model.Nodes[1].OpType != "DequantizeLinear" {
		t.Fatalf("unexpected node ops: %s, %s", model.Nodes[0].OpType, model.Nodes[1].OpType)
	}
	if err := model.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

// TestT18ONNXArtifactVerify menguji validasi ModelArtifact dari fixture ONNX QDQ (T18.0/P22-001).
func TestT18ONNXArtifactVerify(t *testing.T) {
	art, _ := buildT18ONNXArtifact(t)
	if err := art.Validate(); err != nil {
		t.Fatalf("artifact Validate: %v", err)
	}
	if art.Format != ModelFormatONNX {
		t.Fatalf("format = %q, want %q", art.Format, ModelFormatONNX)
	}
	if art.Revision != "t18-onnx-rev-0001" {
		t.Fatalf("revision = %q, want t18-onnx-rev-0001", art.Revision)
	}
	names := map[string]bool{}
	for _, info := range art.TensorInfos {
		names[info.Name] = true
	}
	for _, want := range []string{"x", "scale", "zero_point", "y"} {
		if !names[want] {
			t.Fatalf("artifact missing tensor %q", want)
		}
	}
	// xq is an intermediate value (not an input/initializer/output), so it is
	// not expected in the artifact tensor infos.
	if names["xq"] {
		t.Fatal("xq intermediate value should not be in artifact tensor infos")
	}
}

// TestT18ONNXFileLifecycle menguji muat berkas ONNX tmp dan verifikasi tidak ada
// handle yang bocor setelah penutupan (T18.0/P22-002).
func TestT18ONNXFileLifecycle(t *testing.T) {
	_, data := buildT18ONNXArtifact(t)
	path := writeTempONNX(t, data)

	model, err := interop.ImportONNX(path, interop.DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ImportONNX: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Idempotent close.
	if err := model.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// TestT18ONNXQuantizedOutputQuality membandingkan output QDQ ONNX dengan
// referensi terpin (toleransi terdeklarasi) untuk P22-006/T18.4.
// Model: x(F32) -> QuantizeLinear(scale=0.1,zp=0,axis=0) -> DequantizeLinear -> y(F32).
// Untuk nilai input yang representable persis pada skala 0.1, output harus
// identik (toleransi 0) karena Pure Go deterministik.
func TestT18ONNXQuantizedOutputQuality(t *testing.T) {
	data := buildT18QDQModelONNX(t)
	model, err := interop.ParseONNX(data, interop.DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	exec, err := interop.NewONNXExecutor(model, &compute.ReferenceCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer exec.Close()

	input, err := tensor.NewTensor(model.Inputs[0].DType, 4)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	defer input.Close()
	inputData := []float32{0.1, -0.2, 0.3, -0.4}
	if err := tensor.Write(input, inputData); err != nil {
		t.Fatalf("Write: %v", err)
	}

	out, err := exec.Run(context.Background(), map[string]*tensor.Tensor{"x": input})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	y, ok := out["y"]
	if !ok {
		keys := make([]string, 0, len(out))
		for k := range out {
			keys = append(keys, k)
		}
		t.Fatalf("missing output y, got keys: %v", keys)
	}
	got, err := tensor.Read[float32](y)
	if err != nil {
		t.Fatalf("Read y: %v", err)
	}
	want := []float32{0.1, -0.2, 0.3, -0.4} // pinned reference (representable at scale 0.1)
	const tol = 1e-6
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		if diff > tol {
			t.Fatalf("y[%d] = %v, want %v (tol=%v)", i, got[i], want[i], tol)
		}
	}
}
