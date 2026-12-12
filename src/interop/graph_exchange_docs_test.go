package interop

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestGraphExchangeDocsMatchRegistries (T42.5): panduan kompatibilitas
// pertukaran graf publik harus menyebut setiap operator dari registry
// eksekusi tertutup, subset TensorFlow, dan subset StableHLO — drift
// dokumentasi terhadap kode gagal di sini, bukan di review manusia.

func readGuideDoc(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "..", "docs", "public", "guides", name))
	if err != nil {
		t.Fatalf("read %s: %v", name, err)
	}
	return string(data)
}

func TestGraphExchangeDocsMatchRegistries(t *testing.T) {
	guide := readGuideDoc(t, "GRAPH_COMPATIBILITY.md")
	modelInterop := readGuideDoc(t, "MODEL_INTEROP.md")
	combined := guide + "\n" + modelInterop

	for _, op := range ExecutableOperators() {
		if !strings.Contains(combined, op.ONNXOp) {
			t.Fatalf("ONNX executable operator %q missing from graph exchange docs", op.ONNXOp)
		}
	}
	for op := range tfSupportedOps {
		if !strings.Contains(guide, op) {
			t.Fatalf("TensorFlow subset operator %q missing from GRAPH_COMPATIBILITY.md", op)
		}
	}
	stableHLOSubset := []string{
		"stablehlo.constant", "stablehlo.add", "stablehlo.subtract",
		"stablehlo.multiply", "stablehlo.divide", "stablehlo.maximum",
		"stablehlo.minimum", "stablehlo.exponential", "stablehlo.log",
		"stablehlo.tanh", "stablehlo.sqrt", "stablehlo.negate",
		"stablehlo.dot_general", "stablehlo.broadcast_in_dim",
		"stablehlo.reshape", "stablehlo.transpose",
		"stablehlo.concatenate", "stablehlo.reduce",
		"stablehlo.convolution", "stablehlo.reduce_window",
	}
	for _, op := range stableHLOSubset {
		if !strings.Contains(guide, op) {
			t.Fatalf("StableHLO subset operator %q missing from GRAPH_COMPATIBILITY.md", op)
		}
	}
	for _, op := range onnxLowerableOpsForDocs() {
		if !strings.Contains(guide, op) {
			t.Fatalf("lowerable operator %q missing from GRAPH_COMPATIBILITY.md", op)
		}
	}
	if !strings.Contains(guide, "MLX") || !strings.Contains(guide, "NO-GO") {
		t.Fatalf("GRAPH_COMPATIBILITY.md must state the MLX NO-GO explicitly")
	}
	for _, row := range []string{"| Max |", "| Min |", "| ReduceMax |", "| ReduceMin |"} {
		if !strings.Contains(modelInterop, row) {
			t.Fatalf("MODEL_INTEROP.md operator table missing row %q", row)
		}
	}
}

func onnxLowerableOpsForDocs() []string {
	var out []string
	seen := make(map[string]bool)
	for _, op := range ExecutableOperators() {
		if onnxOpLowerable(op.ONNXOp) && !seen[op.ONNXOp] {
			seen[op.ONNXOp] = true
			out = append(out, op.ONNXOp)
		}
	}
	return out
}
