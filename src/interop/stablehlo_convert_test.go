package interop

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Test T42.2/T42.3: fixture teks StableHLO dipin dari JAX 0.12.1 /
// Flax 0.12.12 (venv converter, generator sesi T42.3); nilai referensi
// adalah output eager JAX pada input yang sama (expected.json).

type shExpected struct {
	Inputs      [][]float32 `json:"inputs"`
	InputShapes [][]int64   `json:"input_shapes"`
	Output      []float32   `json:"output"`
	OutputShape []int64     `json:"output_shape"`
}

func loadShExpected(t *testing.T) map[string]shExpected {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "jax-stablehlo", "expected.json"))
	if err != nil {
		t.Fatalf("read expected.json: %v", err)
	}
	var expected map[string]shExpected
	if err := json.Unmarshal(data, &expected); err != nil {
		t.Fatalf("decode expected.json: %v", err)
	}
	return expected
}

func runShFixture(t *testing.T, name string) {
	t.Helper()
	expected := loadShExpected(t)[name]
	data, err := os.ReadFile(filepath.Join("testdata", "jax-stablehlo", name+"_stablehlo.mlir"))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	model, err := ParseStableHLO(data, DefaultONNXLimits(), "")
	if err != nil {
		t.Fatalf("ParseStableHLO(%s): %v", name, err)
	}
	t.Cleanup(func() { _ = model.Close() })
	inputs := make(map[string]*tensor.Tensor)
	for i, flat := range expected.Inputs {
		inputs[inputName(i)] = tranche1Tensor(t, flat, expected.InputShapes[i]...)
	}
	outputs := tranche1Run(t, model, inputs)
	value, _ := tfSingleOutput(t, outputs)
	metadata, err := value.Metadata()
	if err != nil {
		t.Fatalf("output Metadata: %v", err)
	}
	dims := metadata.Shape().Dims()
	if len(dims) != len(expected.OutputShape) {
		t.Fatalf("%s output dims = %v, want %v", name, dims, expected.OutputShape)
	}
	for i := range dims {
		if dims[i] != expected.OutputShape[i] {
			t.Fatalf("%s output dims = %v, want %v", name, dims, expected.OutputShape)
		}
	}
	tranche1CloseTo(t, tranche1Read(t, value), expected.Output)
}

func inputName(i int) string {
	return "arg" + string(rune('0'+i))
}

func TestStableHLOMLPParity(t *testing.T)           { runShFixture(t, "mlp") }
func TestStableHLOCNNParity(t *testing.T)           { runShFixture(t, "cnn") }
func TestStableHLOLogSoftmaxParity(t *testing.T)    { runShFixture(t, "log_softmax") }
func TestStableHLOMiscParity(t *testing.T)          { runShFixture(t, "misc") }
func TestStableHLOShapesParity(t *testing.T)        { runShFixture(t, "shapes") }
func TestStableHLOBatchedMatMulParity(t *testing.T) { runShFixture(t, "bmm") }
func TestStableHLOFlaxMLPParity(t *testing.T)       { runShFixture(t, "flax_mlp") }
func TestStableHLOFlaxCNNParity(t *testing.T)       { runShFixture(t, "flax_cnn") }

func TestStableHLOMLPReportsExecutorFallbackWhenLowered(t *testing.T) {
	// MLP hasil konversi StableHLO memuat op Max (relu hasil inline
	// dari maximum) yang tidak punya op compiler: lowering T42.4
	// harus menolaknya di prescan dan hanya berjalan lewat fallback
	// executor eksplisit yang terlaporkan.
	expected := loadShExpected(t)["mlp"]
	data, err := os.ReadFile(filepath.Join("testdata", "jax-stablehlo", "mlp_stablehlo.mlir"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	model, err := ParseStableHLO(data, DefaultONNXLimits(), "")
	if err != nil {
		t.Fatalf("ParseStableHLO(mlp): %v", err)
	}
	t.Cleanup(func() { _ = model.Close() })
	x := tranche1Tensor(t, expected.Inputs[0], expected.InputShapes[0]...)
	if _, report, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"arg0": x}, ONNXLoweringOptions{}); err == nil {
		t.Fatalf("lowering without fallback succeeded on Max graph (report %+v)", report)
	}
	outputs, report, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"arg0": x}, ONNXLoweringOptions{AllowExecutorFallback: true})
	if err != nil {
		t.Fatalf("lowering with fallback: %v (report %+v)", err, report)
	}
	defer loweringCloseOutputs(t, outputs)
	if !report.FallbackUsed {
		t.Fatalf("fallback must be reported for Max-bearing graph: %+v", report)
	}
	foundMax := false
	for _, op := range report.UnsupportedOps {
		if op == "Max" {
			foundMax = true
		}
	}
	if !foundMax {
		t.Fatalf("UnsupportedOps = %v, want it to name Max", report.UnsupportedOps)
	}
	value, _ := tfSingleOutput(t, outputs)
	tranche1CloseTo(t, tranche1Read(t, value), expected.Output)
}

func TestStableHLOUnsupportedSineRejected(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "jax-stablehlo", "unsupported_stablehlo.mlir"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	_, err = ParseStableHLO(data, DefaultONNXLimits(), "")
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("sine graph error = %v, want ErrUnsupportedOperation", err)
	}
	if !strings.Contains(err.Error(), "sine") {
		t.Fatalf("rejection must name the operator, got: %v", err)
	}
}

func TestStableHLODynamicShapeRejected(t *testing.T) {
	text := `module { func.func public @main(%arg0: tensor<?x8xf32>) -> tensor<?x8xf32> { return %arg0 : tensor<?x8xf32> } }`
	_, err := ParseStableHLO([]byte(text), DefaultONNXLimits(), "")
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("dynamic shape error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestStableHLOMalformedAndLimits(t *testing.T) {
	fixture, err := os.ReadFile(filepath.Join("testdata", "jax-stablehlo", "mlp_stablehlo.mlir"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	if _, err := ParseStableHLO(fixture[:64], DefaultONNXLimits(), ""); err == nil {
		t.Fatalf("truncated StableHLO parsed without error")
	}
	limits := DefaultONNXLimits()
	limits.MaxFileBytes = 16
	limits.MaxMessageBytes = 16
	_, err = ParseStableHLO(fixture, limits, "")
	var limitErr *ResourceLimitError
	if !errors.As(err, &limitErr) {
		t.Fatalf("tiny limit error = %v, want ResourceLimitError", err)
	}
	// Korupsi deterministik tidak boleh panic.
	for pos := 0; pos < len(fixture); pos += 211 {
		corrupt := append([]byte(nil), fixture...)
		corrupt[pos] ^= 0xff
		model, err := ParseStableHLO(corrupt, DefaultONNXLimits(), "")
		if err == nil {
			_ = model.Close()
		}
	}
}
