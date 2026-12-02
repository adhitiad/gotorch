package interop

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestImportONNXRoundTrip(t *testing.T) {
	data := simpleONNXModel()
	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	if model.IRVersion != 8 {
		t.Fatalf("IRVersion = %d, want 8", model.IRVersion)
	}
	if version, ok := model.Opset(""); !ok || version != 13 {
		t.Fatalf("opset = %d, %v", version, ok)
	}
	if model.Name != "graph" {
		t.Fatalf("graph name = %q", model.Name)
	}
	if len(model.Inputs) != 1 || len(model.Outputs) != 1 || len(model.Nodes) != 1 {
		t.Fatalf("graph sizes = %d/%d/%d", len(model.Inputs), len(model.Outputs), len(model.Nodes))
	}
	node := model.Nodes[0]
	if node.GoTorchOp != "add" || node.Status != StatusExperimental {
		t.Fatalf("mapped node = %+v", node)
	}
	if shape, ok := model.ValueShape("x"); !ok || len(shape) != 1 || shape[0] != 2 {
		t.Fatalf("x shape = %v, %v", shape, ok)
	}
	if value, ok := model.ValueDType("w"); !ok || value != dtype.Float32 {
		t.Fatalf("w dtype = %s, %v", value, ok)
	}
	if names := model.InitializerNames(); len(names) != 1 || names[0] != "w" {
		t.Fatalf("initializers = %v", names)
	}
	weight, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer(w): %v", err)
	}
	defer weight.Close()
	values, err := tensor.Read[float32](weight)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if len(values) != 2 || values[0] != 2 || values[1] != 3 {
		t.Fatalf("initializer values = %v", values)
	}

	nodes := model.NodesCopy()
	nodes[0].OpType = "mutated"
	if model.Nodes[0].OpType != "Add" {
		t.Fatal("NodesCopy aliases model nodes")
	}
	inputs := model.InputsCopy()
	inputs[0].Shape[0] = 99
	if shape, _ := model.ValueShape("x"); shape[0] != 2 {
		t.Fatal("InputsCopy aliases model shapes")
	}
	initializer, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("second Initializer: %v", err)
	}
	initializerValues, err := tensor.Read[float32](initializer)
	if err != nil {
		t.Fatalf("second tensor.Read: %v", err)
	}
	initializerValues[0] = 99
	second, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("third Initializer: %v", err)
	}
	secondValues, err := tensor.Read[float32](second)
	if err != nil {
		t.Fatalf("third tensor.Read: %v", err)
	}
	_ = initializer.Close()
	_ = second.Close()
	if secondValues[0] != 2 {
		t.Fatal("Initializer aliases stored tensor")
	}
	if err := model.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestImportONNXFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := os.WriteFile(path, simpleONNXModel(), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}
	model, err := ImportONNX(path, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ImportONNX: %v", err)
	}
	defer model.Close()
	if len(model.Nodes) != 1 {
		t.Fatalf("nodes = %d", len(model.Nodes))
	}
}

func TestParseONNXRejectsUnsupportedFeatures(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want error
	}{
		{
			name: "unknown operator",
			data: onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 1, 2)},
				[][]byte{onnxValueInfo("y", 1, 2)},
				[][]byte{onnxNode("bad", "Unknown", []string{"x"}, []string{"y"})},
				nil,
			)),
			want: errs.ErrUnsupportedOperation,
		},
		{
			name: "unsupported domain",
			data: func() []byte {
				node := pbString(1, "custom")
				node = append(node, pbString(2, "x")...)
				node = append(node, pbString(3, "y")...)
				node = append(node, pbString(4, "custom.domain")...)
				node = append(node, pbString(5, "Add")...)
				return onnxModelBytes(8, 13, onnxGraph(
					[][]byte{onnxValueInfo("x", 1, 2)},
					[][]byte{onnxValueInfo("y", 1, 2)},
					[][]byte{node}, nil,
				))
			}(),
			want: errs.ErrUnsupportedOperation,
		},
		{
			name: "unsupported dtype",
			data: onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 14, 2)},
				[][]byte{onnxValueInfo("y", 1, 2)},
				nil, nil,
			)),
			want: errs.ErrUnsupportedDType,
		},
		{
			name: "unknown opset",
			data: onnxModelBytes(8, 23, onnxGraph(nil, nil, nil, nil)),
			want: errs.ErrUnsupportedSerializationVersion,
		},
		{
			name: "unsupported ir version",
			data: onnxModelBytes(11, 13, onnxGraph(nil, nil, nil, nil)),
			want: errs.ErrUnsupportedSerializationVersion,
		},
		{
			name: "missing default opset",
			data: func() []byte {
				model := pbVarint(1, 8)
				opsetImport := append(pbString(1, "custom"), pbVarint(2, 13)...)
				model = append(model, pbMessage(2, opsetImport)...)
				return append(model, pbMessage(7, onnxGraph(nil, nil, nil, nil))...)
			}(),
			want: errs.ErrInvalidSerialization,
		},
		{
			name: "undefined input",
			data: onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 1, 2)},
				[][]byte{onnxValueInfo("y", 1, 2)},
				[][]byte{onnxNode("add", "Add", []string{"x", "missing"}, []string{"y"})},
				nil,
			)),
			want: errs.ErrInvalidSerialization,
		},
		{
			name: "missing output producer",
			data: onnxModelBytes(8, 13, onnxGraph(
				nil,
				[][]byte{onnxValueInfo("y", 1, 2)},
				nil, nil,
			)),
			want: errs.ErrInvalidSerialization,
		},
		{
			name: "bad rank",
			data: onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 1, 3)},
				[][]byte{onnxValueInfo("y", 1, 2)},
				[][]byte{onnxNode("matmul", "MatMul", []string{"x", "x"}, []string{"y"})},
				nil,
			)),
			want: errs.ErrUnsupportedOperation,
		},
		{
			name: "unsupported reshape",
			data: func() []byte {
				attribute := append(pbString(1, "allowzero"), pbVarint(3, 1)...)
				node := onnxNodeWithAttrs("reshape", "Reshape", []string{"x", "shape"}, []string{"y"}, [][]byte{attribute})
				return onnxModelBytes(8, 13, onnxGraph(
					[][]byte{onnxValueInfo("x", 1, 2)},
					[][]byte{onnxValueInfo("y", 1, 2)},
					[][]byte{node},
					[][]byte{onnxRawInitializer("shape", []int64{1}, 7, []byte{2, 0, 0, 0, 0, 0, 0, 0})},
				))
			}(),
			want: errs.ErrUnsupportedOperation,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model, err := ParseONNX(tc.data, DefaultONNXLimits())
			if model != nil {
				_ = model.Close()
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("ParseONNX error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestParseONNXRejectsMalformedPayloads(t *testing.T) {
	cases := []struct {
		name string
		data []byte
	}{
		{"truncated varint", []byte{0x08, 0x80}},
		{"invalid wire", []byte{0x0f}},
		{"trailing bytes", append(simpleONNXModel(), 0x00)},
		{"duplicate ir version", append(pbVarint(1, 8), pbVarint(1, 8)...)},
		{"truncated message", []byte{0x3a, 0x05, 0x08}},
		{"bad initializer bytes", onnxModelBytes(8, 13, onnxGraph(
			nil, nil, nil,
			[][]byte{onnxRawInitializer("w", []int64{2}, 1, []byte{1, 2, 3})},
		))},
		{"bad bool raw byte", onnxModelBytes(8, 13, onnxGraph(
			nil, nil, nil,
			[][]byte{onnxRawInitializer("b", []int64{2}, 9, []byte{0, 2})},
		))},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model, err := ParseONNX(tc.data, DefaultONNXLimits())
			if model != nil {
				_ = model.Close()
			}
			if !errors.Is(err, errs.ErrInvalidSerialization) {
				t.Fatalf("ParseONNX error = %v, want ErrInvalidSerialization", err)
			}
		})
	}
}

func TestParseONNXEnforcesLimits(t *testing.T) {
	data := simpleONNXModel()
	limits := DefaultONNXLimits()
	limits.MaxFileBytes = 8
	limits.MaxMessageBytes = 8
	if _, err := ParseONNX(data, limits); !IsResourceLimit(err) {
		t.Fatalf("file limit error = %v", err)
	}

	limits = DefaultONNXLimits()
	limits.MaxMessageBytes = 4
	if _, err := ParseONNX(data, limits); !IsResourceLimit(err) {
		t.Fatalf("message limit error = %v", err)
	}

	limits = DefaultONNXLimits()
	limits.MaxNodes = 1
	twoNodes := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{
			onnxNode("first", "Relu", []string{"x"}, []string{"tmp"}),
			onnxNode("second", "Relu", []string{"tmp"}, []string{"y"}),
		}, nil,
	))
	if _, err := ParseONNX(twoNodes, limits); !IsResourceLimit(err) {
		t.Fatalf("node limit error = %v", err)
	}

	limits = DefaultONNXLimits()
	limits.MaxElements = 1
	if _, err := ParseONNX(data, limits); !IsResourceLimit(err) {
		t.Fatalf("element limit error = %v", err)
	}

	limits = DefaultONNXLimits()
	limits.MaxStringBytes = 1
	if _, err := ParseONNX(data, limits); !IsResourceLimit(err) {
		t.Fatalf("string limit error = %v", err)
	}
}

func TestONNXLimitsValidation(t *testing.T) {
	limits := DefaultONNXLimits()
	if err := limits.Validate(); err != nil {
		t.Fatalf("default limits: %v", err)
	}
	limits.MaxMessageBytes = int(limits.MaxFileBytes) + 1
	if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("inconsistent limits error = %v", err)
	}
}

func TestONNXModelCloseIsIdempotentAndUseAfterClose(t *testing.T) {
	model, err := ParseONNX(simpleONNXModel(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	name := model.InitializerNames()[0]
	if _, err := model.Initializer(name); err != nil {
		t.Fatalf("Initializer before close: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := model.Initializer(name); err == nil {
		t.Fatal("Initializer after close should fail")
	}
}
