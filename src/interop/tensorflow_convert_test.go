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

// Test T42.2: GraphDef beku dan SavedModel beku TensorFlow dipin sebagai
// fixture biner dari TF 2.22 (tools/tensorflow-checkpoint-converter venv,
// generator sesi T42.2); nilai referensi adalah output eager TF pada
// input yang sama (expected.json), bukan keluaran GoTorch itu sendiri.

type tfExpected struct {
	MLPInput   [][]float64     `json:"mlp_input"`
	MLPOutput  [][]float64     `json:"mlp_output"`
	ConvInput  [][][][]float64 `json:"conv_input"`
	ConvOutput [][][][]float64 `json:"conv_output"`
}

func loadTFExpected(t *testing.T) tfExpected {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "tensorflow-graph", "expected.json"))
	if err != nil {
		t.Fatalf("read expected.json: %v", err)
	}
	var expected tfExpected
	if err := json.Unmarshal(data, &expected); err != nil {
		t.Fatalf("decode expected.json: %v", err)
	}
	return expected
}

func flatten2D(rows [][]float64) []float32 {
	out := make([]float32, 0)
	for _, row := range rows {
		for _, v := range row {
			out = append(out, float32(v))
		}
	}
	return out
}

func flatten4D(values [][][][]float64) []float32 {
	out := make([]float32, 0)
	for _, a := range values {
		for _, b := range a {
			for _, c := range b {
				for _, v := range c {
					out = append(out, float32(v))
				}
			}
		}
	}
	return out
}

func readTFGraphFixture(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "tensorflow-graph", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return data
}

func closeConvertedModel(t *testing.T, model *ONNXModel) {
	t.Helper()
	t.Cleanup(func() { _ = model.Close() })
}

func tfSingleOutput(t *testing.T, outputs map[string]*tensor.Tensor) (*tensor.Tensor, string) {
	t.Helper()
	if len(outputs) != 1 {
		t.Fatalf("executor outputs = %v, want exactly one", keysOf(outputs))
	}
	for name, value := range outputs {
		return value, name
	}
	return nil, ""
}

func keysOf(outputs map[string]*tensor.Tensor) []string {
	names := make([]string, 0, len(outputs))
	for name := range outputs {
		names = append(names, name)
	}
	return names
}

func TestTFGraphDefMLPFrozenParity(t *testing.T) {
	expected := loadTFExpected(t)
	model, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_mlp.pb"), DefaultONNXLimits(), nil)
	if err != nil {
		t.Fatalf("ParseTFGraphDef(mlp): %v", err)
	}
	closeConvertedModel(t, model)
	inputs := model.InputsCopy()
	if len(inputs) != 1 || inputs[0].Name != "x" {
		t.Fatalf("converted inputs = %+v, want [x]", inputs)
	}
	x := tranche1Tensor(t, flatten2D(expected.MLPInput), 2, 8)
	outputs := tranche1Run(t, model, map[string]*tensor.Tensor{"x": x})
	value, name := tfSingleOutput(t, outputs)
	tranche1CloseTo(t, tranche1Read(t, value), flatten2D(expected.MLPOutput))
	_ = name
	// Batas lowering T42.4: batch dinamis (-1) pada fixture ini memang
	// domain executor; lowering compiler menolaknya secara eksplisit.
	if _, _, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"x": x}, ONNXLoweringOptions{}); err == nil {
		t.Fatalf("RunCompiledONNX on dynamic-batch TF graph succeeded, want explicit rejection")
	}
}

func TestTFGraphDefMLPStaticBatchCompilesAndMatches(t *testing.T) {
	expected := loadTFExpected(t)
	model, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_mlp_static.pb"), DefaultONNXLimits(), nil)
	if err != nil {
		t.Fatalf("ParseTFGraphDef(mlp_static): %v", err)
	}
	closeConvertedModel(t, model)
	// Hasil konversi TF statis dapat direndahkan ke IR compiler (T42.4)
	// dan hasilnya sama dengan referensi eager TF.
	x1 := tranche1Tensor(t, flatten2D(expected.MLPInput), 2, 8)
	compiled, report, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"x": x1}, ONNXLoweringOptions{})
	if err != nil {
		t.Fatalf("RunCompiledONNX(tf mlp static): %v (report %+v)", err, report)
	}
	if report.FallbackUsed {
		t.Fatalf("static TF graph must lower without executor fallback: %+v", report)
	}
	defer loweringCloseOutputs(t, compiled)
	value, _ := tfSingleOutput(t, compiled)
	tranche1CloseTo(t, tranche1Read(t, value), flatten2D(expected.MLPOutput))
}

func TestTFGraphDefConvFrozenParity(t *testing.T) {
	expected := loadTFExpected(t)
	model, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_conv.pb"), DefaultONNXLimits(), nil)
	if err != nil {
		t.Fatalf("ParseTFGraphDef(conv): %v", err)
	}
	closeConvertedModel(t, model)
	x := tranche1Tensor(t, flatten4D(expected.ConvInput), 1, 4, 4, 1)
	outputs := tranche1Run(t, model, map[string]*tensor.Tensor{"x": x})
	value, _ := tfSingleOutput(t, outputs)
	metadata, err := value.Metadata()
	if err != nil {
		t.Fatalf("output Metadata: %v", err)
	}
	dims := metadata.Shape().Dims()
	wantDims := []int64{1, 2, 2, 2}
	if len(dims) != len(wantDims) {
		t.Fatalf("conv output dims = %v, want %v (NHWC)", dims, wantDims)
	}
	for i := range wantDims {
		if dims[i] != wantDims[i] {
			t.Fatalf("conv output dims = %v, want %v (NHWC)", dims, wantDims)
		}
	}
	tranche1CloseTo(t, tranche1Read(t, value), flatten4D(expected.ConvOutput))
}

func TestTFSavedModelFrozenParity(t *testing.T) {
	expected := loadTFExpected(t)
	dir := filepath.Join("testdata", "tensorflow-graph", "savedmodel_frozen")
	model, signature, err := ImportTFSavedModel(dir, DefaultONNXLimits(), "")
	if err != nil {
		t.Fatalf("ImportTFSavedModel(frozen): %v", err)
	}
	closeConvertedModel(t, model)
	if signature == nil || signature.Name != "serving_default" {
		t.Fatalf("signature = %+v, want serving_default", signature)
	}
	if got := signature.InputNames(); len(got) != 1 || got[0] != "x" {
		t.Fatalf("signature inputs = %v, want [x]", got)
	}
	if got := signature.OutputNames(); len(got) != 1 || got[0] != "output_0" {
		t.Fatalf("signature outputs = %v, want [output_0]", got)
	}
	inputs := model.InputsCopy()
	if len(inputs) != 1 || inputs[0].Name != "x" {
		t.Fatalf("converted inputs = %+v, want signature-renamed [x]", inputs)
	}
	outputsInfo := model.OutputsCopy()
	if len(outputsInfo) != 1 || outputsInfo[0].Name != "output_0" {
		t.Fatalf("converted outputs = %+v, want [output_0]", outputsInfo)
	}
	x := tranche1Tensor(t, flatten2D(expected.MLPInput), 2, 8)
	outputs := tranche1Run(t, model, map[string]*tensor.Tensor{"x": x})
	value, name := tfSingleOutput(t, outputs)
	if name != "output_0" {
		t.Fatalf("executor output name = %q, want output_0", name)
	}
	tranche1CloseTo(t, tranche1Read(t, value), flatten2D(expected.MLPOutput))
}

func TestTFSavedModelUnfrozenRejected(t *testing.T) {
	dir := filepath.Join("testdata", "tensorflow-graph", "savedmodel_unfrozen")
	_, _, err := ImportTFSavedModel(dir, DefaultONNXLimits(), "")
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unfrozen SavedModel error = %v, want ErrUnsupportedOperation", err)
	}
	if !strings.Contains(err.Error(), "StatefulPartitionedCall") && !strings.Contains(err.Error(), "VarHandleOp") {
		t.Fatalf("unfrozen rejection must name the stateful operator, got: %v", err)
	}
}

func TestTFGraphDefUnsupportedErfRejected(t *testing.T) {
	_, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_erf.pb"), DefaultONNXLimits(), nil)
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Erf graph error = %v, want ErrUnsupportedOperation", err)
	}
	if !strings.Contains(err.Error(), "Erf") {
		t.Fatalf("rejection must name Erf, got: %v", err)
	}
}

func TestTFGraphDefMalformedAndLimits(t *testing.T) {
	if _, err := ParseTFGraphDef([]byte{0x0a, 0x05, 0x01}, DefaultONNXLimits(), nil); err == nil {
		t.Fatalf("truncated GraphDef parsed without error")
	}
	limits := DefaultONNXLimits()
	limits.MaxFileBytes = 10
	limits.MaxMessageBytes = 10
	_, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_mlp.pb"), limits, nil)
	var limitErr *ResourceLimitError
	if !errors.As(err, &limitErr) {
		t.Fatalf("tiny limit error = %v, want ResourceLimitError", err)
	}
}

func TestTFGraphDefCorruptInputsDoNotPanic(t *testing.T) {
	fixture := readTFGraphFixture(t, "frozen_mlp.pb")
	// Truncation pada berbagai panjang dan pembalikan byte deterministik:
	// parser adalah permukaan input tak tepercaya, jadi kegagalan apa pun
	// harus berupa error, bukan panic.
	for n := 0; n < len(fixture); n += 97 {
		model, err := ParseTFGraphDef(fixture[:n], DefaultONNXLimits(), nil)
		if err == nil {
			_ = model.Close()
		}
	}
	for pos := 0; pos < len(fixture); pos += 37 {
		corrupt := append([]byte(nil), fixture...)
		corrupt[pos] ^= 0xff
		model, err := ParseTFGraphDef(corrupt, DefaultONNXLimits(), nil)
		if err == nil {
			_ = model.Close()
		}
	}
	sm := readTFGraphFixture(t, filepath.Join("savedmodel_frozen", "saved_model.pb"))
	for n := 0; n < len(sm); n += 113 {
		model, _, err := ParseTFSavedModel(sm[:n], DefaultONNXLimits(), "")
		if err == nil {
			_ = model.Close()
		}
	}
}

func TestTFGraphDefExplicitOutputSelection(t *testing.T) {
	model, err := ParseTFGraphDef(readTFGraphFixture(t, "frozen_mlp.pb"), DefaultONNXLimits(), []string{"add_1:0"})
	if err != nil {
		t.Fatalf("ParseTFGraphDef explicit output: %v", err)
	}
	closeConvertedModel(t, model)
	outputs := model.OutputsCopy()
	if len(outputs) != 1 || outputs[0].Name != "add_1" {
		t.Fatalf("explicit outputs = %+v, want [add_1]", outputs)
	}
}
