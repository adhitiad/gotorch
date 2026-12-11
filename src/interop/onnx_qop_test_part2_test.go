package interop

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestParseONNXQOpsEndToEnd(t *testing.T) {
	// Urutan: x f32 -> DynamicQuantizeLinear -> (y uint8, scale, zp) sebagai
	// output graf tambahan agar parser mendaftarkan ketiganya.
	node := onnxNode("dq", "DynamicQuantizeLinear", []string{"x"}, []string{"y", "y_scale", "y_zp"})
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 3)},
		[][]byte{onnxValueInfo("y", 2, 3)},
		[][]byte{node},
		nil,
	))
	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX DynamicQuantizeLinear model: %v", err)
	}
	defer model.Close()
	if model.Nodes[0].GoTorchOp != onnxKernelDynamicQuantizeLinear {
		t.Fatalf("node GoTorchOp = %q, want %q", model.Nodes[0].GoTorchOp, onnxKernelDynamicQuantizeLinear)
	}
	if dt, ok := model.ValueDType("y"); !ok || dt != dtype.Uint8 {
		t.Fatalf("y dtype = %s, %v; want uint8", dt, ok)
	}
	if dt, ok := model.ValueDType("y_scale"); !ok || dt != dtype.Float32 {
		t.Fatalf("y_scale dtype = %s, %v; want float32", dt, ok)
	}
	if dt, ok := model.ValueDType("y_zp"); !ok || dt != dtype.Uint8 {
		t.Fatalf("y_zp dtype = %s, %v; want uint8", dt, ok)
	}
}
