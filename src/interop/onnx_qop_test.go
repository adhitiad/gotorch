package interop

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func qopModel(nodes []ONNXNode, inputs, outputs []ONNXValueInfo, inits map[string]*tensor.Tensor) *ONNXModel {
	return &ONNXModel{
		IRVersion:    8,
		Opsets:       map[string]int64{"": 13},
		Name:         "qop-test",
		Inputs:       inputs,
		Outputs:      outputs,
		Nodes:        nodes,
		initializers: inits,
		limits:       DefaultONNXLimits(),
	}
}

func mustTensorI64(t *testing.T, values []int64, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return v
}

func mustTensorI8(t *testing.T, values []int8, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return v
}

func mustTensorU8(t *testing.T, values []uint8, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return v
}

func mustTensorI32(t *testing.T, values []int32, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return v
}

func TestONNXExecutorDynamicQuantizeLinear(t *testing.T) {
	model := qopModel(
		[]ONNXNode{{
			Name:       "dq",
			OpType:     "DynamicQuantizeLinear",
			Inputs:     []string{"x"},
			Outputs:    []string{"y", "y_scale", "y_zp"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelDynamicQuantizeLinear,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true}},
		[]ONNXValueInfo{
			{Name: "y", DType: dtype.Uint8, Shape: []int64{4}, ShapeKnown: true},
			{Name: "y_scale", DType: dtype.Float32, Shape: []int64{}, ShapeKnown: true},
			{Name: "y_zp", DType: dtype.Uint8, Shape: []int64{}, ShapeKnown: true},
		},
		map[string]*tensor.Tensor{},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// x in [0, 2.55]: scale = 2.55/255 = 0.01, zp = round(0/0.01) = 0.
	// y = round(x/0.01) = [0, 100, 200, 255].
	x := mustTensorF32(t, []float32{0, 1.0, 2.0, 2.55}, 4)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	y, err := tensor.Read[uint8](outputs["y"])
	if err != nil {
		t.Fatalf("Read y: %v", err)
	}
	wantY := []uint8{0, 100, 200, 255}
	for i := range wantY {
		if y[i] != wantY[i] {
			t.Fatalf("y[%d] = %d, want %d", i, y[i], wantY[i])
		}
	}
	scaleVals, err := tensor.Read[float32](outputs["y_scale"])
	if err != nil {
		t.Fatalf("Read scale: %v", err)
	}
	if len(scaleVals) != 1 || math.Abs(float64(scaleVals[0]-0.01)) > 1e-6 {
		t.Fatalf("scale = %v, want [0.01]", scaleVals)
	}
	zpVals, err := tensor.Read[uint8](outputs["y_zp"])
	if err != nil {
		t.Fatalf("Read zp: %v", err)
	}
	if len(zpVals) != 1 || zpVals[0] != 0 {
		t.Fatalf("zp = %v, want [0]", zpVals)
	}
}

func TestONNXExecutorDynamicQuantizeLinearNegativeRange(t *testing.T) {
	model := qopModel(
		[]ONNXNode{{
			Name:       "dq",
			OpType:     "DynamicQuantizeLinear",
			Inputs:     []string{"x"},
			Outputs:    []string{"y", "y_scale", "y_zp"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelDynamicQuantizeLinear,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{{Name: "x", DType: dtype.Float32, Shape: []int64{3}, ShapeKnown: true}},
		[]ONNXValueInfo{
			{Name: "y", DType: dtype.Uint8, Shape: []int64{3}, ShapeKnown: true},
			{Name: "y_scale", DType: dtype.Float32, Shape: []int64{}, ShapeKnown: true},
			{Name: "y_zp", DType: dtype.Uint8, Shape: []int64{}, ShapeKnown: true},
		},
		map[string]*tensor.Tensor{},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// x in [-1.27, 1.28]: range 2.55, scale 0.01, zp = round(1.27/0.01)=127.
	// y = round(x/0.01)+127 = [0, 127, 255] (approx for -1.27, 0, 1.28).
	x := mustTensorF32(t, []float32{-1.27, 0, 1.28}, 3)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	y, err := tensor.Read[uint8](outputs["y"])
	if err != nil {
		t.Fatalf("Read y: %v", err)
	}
	if y[0] > 2 || y[1] < 125 || y[1] > 129 || y[2] < 253 {
		t.Fatalf("y = %v, want approx [0 127 255]", y)
	}
	zpVals, err := tensor.Read[uint8](outputs["y_zp"])
	if err != nil {
		t.Fatalf("Read zp: %v", err)
	}
	if len(zpVals) != 1 || zpVals[0] != 127 {
		t.Fatalf("zp = %v, want [127]", zpVals)
	}
}

func TestONNXExecutorMatMulInteger(t *testing.T) {
	aZP := mustTensorU8(t, []uint8{1}, 1)
	defer aZP.Close()
	bZP := mustTensorU8(t, []uint8{0}, 1)
	defer bZP.Close()
	model := qopModel(
		[]ONNXNode{{
			Name:       "mmi",
			OpType:     "MatMulInteger",
			Inputs:     []string{"A", "B", "a_zp", "b_zp"},
			Outputs:    []string{"Y"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelMatMulInteger,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{
			{Name: "A", DType: dtype.Int8, Shape: []int64{2, 3}, ShapeKnown: true},
			{Name: "B", DType: dtype.Int8, Shape: []int64{3, 2}, ShapeKnown: true},
		},
		[]ONNXValueInfo{{Name: "Y", DType: dtype.Int32, Shape: []int64{2, 2}, ShapeKnown: true}},
		map[string]*tensor.Tensor{"a_zp": aZP, "b_zp": bZP},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// A = [[2,3,4],[5,6,7]] (azp=1 -> [[1,2,3],[4,5,6]])
	// B = [[1,0],[0,1],[1,1]] (bzp=0)
	// Y = [[1*1+2*0+3*1, 1*0+2*1+3*1], [4*1+5*0+6*1, 4*0+5*1+6*1]] = [[4,5],[10,11]]
	A := mustTensorI8(t, []int8{2, 3, 4, 5, 6, 7}, 2, 3)
	defer A.Close()
	B := mustTensorI8(t, []int8{1, 0, 0, 1, 1, 1}, 3, 2)
	defer B.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[int32](outputs["Y"])
	if err != nil {
		t.Fatalf("Read Y: %v", err)
	}
	want := []int32{4, 5, 10, 11}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("Y[%d] = %d, want %d", i, vals[i], want[i])
		}
	}
}

func TestONNXExecutorMatMulIntegerOptionalZP(t *testing.T) {
	// Tanpa titik nol (input opsional kosong): posisi harus tetap stabil.
	model := qopModel(
		[]ONNXNode{{
			Name:       "mmi",
			OpType:     "MatMulInteger",
			Inputs:     []string{"A", "B", "", ""},
			Outputs:    []string{"Y"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelMatMulInteger,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{
			{Name: "A", DType: dtype.Int8, Shape: []int64{1, 2}, ShapeKnown: true},
			{Name: "B", DType: dtype.Int8, Shape: []int64{2, 1}, ShapeKnown: true},
		},
		[]ONNXValueInfo{{Name: "Y", DType: dtype.Int32, Shape: []int64{1, 1}, ShapeKnown: true}},
		map[string]*tensor.Tensor{},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	A := mustTensorI8(t, []int8{3, 4}, 1, 2)
	defer A.Close()
	B := mustTensorI8(t, []int8{5, 6}, 2, 1)
	defer B.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[int32](outputs["Y"])
	if err != nil {
		t.Fatalf("Read Y: %v", err)
	}
	if len(vals) != 1 || vals[0] != 39 { // 3*5 + 4*6 = 39
		t.Fatalf("Y = %v, want [39]", vals)
	}
}

func TestONNXExecutorQLinearAdd(t *testing.T) {
	aScale := mustTensorF32(t, []float32{0.1}, 1)
	defer aScale.Close()
	bScale := mustTensorF32(t, []float32{0.2}, 1)
	defer bScale.Close()
	cScale := mustTensorF32(t, []float32{0.3}, 1)
	defer cScale.Close()
	aZP := mustTensorI8(t, []int8{0}, 1)
	defer aZP.Close()
	bZP := mustTensorI8(t, []int8{0}, 1)
	defer bZP.Close()
	cZP := mustTensorI8(t, []int8{0}, 1)
	defer cZP.Close()
	model := qopModel(
		[]ONNXNode{{
			Name:       "qadd",
			OpType:     "QLinearAdd",
			Inputs:     []string{"A", "B", "a_scale", "b_scale", "a_zp", "b_zp", "c_scale", "c_zp"},
			Outputs:    []string{"Y"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelQLinearAdd,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{
			{Name: "A", DType: dtype.Int8, Shape: []int64{3}, ShapeKnown: true},
			{Name: "B", DType: dtype.Int8, Shape: []int64{3}, ShapeKnown: true},
		},
		[]ONNXValueInfo{{Name: "Y", DType: dtype.Int8, Shape: []int64{3}, ShapeKnown: true}},
		map[string]*tensor.Tensor{
			"a_scale": aScale, "b_scale": bScale, "c_scale": cScale,
			"a_zp": aZP, "b_zp": bZP, "c_zp": cZP,
		},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// A=[10,20,30]*0.1=[1,2,3]; B=[5,5,5]*0.2=[1,1,1]; sum=[2,3,4];
	// Y = round(sum/0.3) = [7,10,13].
	A := mustTensorI8(t, []int8{10, 20, 30}, 3)
	defer A.Close()
	B := mustTensorI8(t, []int8{5, 5, 5}, 3)
	defer B.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[int8](outputs["Y"])
	if err != nil {
		t.Fatalf("Read Y: %v", err)
	}
	want := []int8{7, 10, 13}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("Y[%d] = %d, want %d", i, vals[i], want[i])
		}
	}
}

func TestONNXExecutorQLinearAddSaturation(t *testing.T) {
	aScale := mustTensorF32(t, []float32{1.0}, 1)
	defer aScale.Close()
	bScale := mustTensorF32(t, []float32{1.0}, 1)
	defer bScale.Close()
	model := qopModel(
		[]ONNXNode{{
			Name:       "qadd",
			OpType:     "QLinearAdd",
			Inputs:     []string{"A", "B", "a_scale", "b_scale"},
			Outputs:    []string{"Y"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelQLinearAdd,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{
			{Name: "A", DType: dtype.Int8, Shape: []int64{1}, ShapeKnown: true},
			{Name: "B", DType: dtype.Int8, Shape: []int64{1}, ShapeKnown: true},
		},
		[]ONNXValueInfo{{Name: "Y", DType: dtype.Int8, Shape: []int64{1}, ShapeKnown: true}},
		map[string]*tensor.Tensor{"a_scale": aScale, "b_scale": bScale},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	// c_scale default = 1+1=2; A=100,B=100 -> sum=200 -> round(200/2)=100.
	// A=127,B=127 -> sum=254 -> 127.
	A := mustTensorI8(t, []int8{127}, 1)
	defer A.Close()
	B := mustTensorI8(t, []int8{127}, 1)
	defer B.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[int8](outputs["Y"])
	if err != nil {
		t.Fatalf("Read Y: %v", err)
	}
	if len(vals) != 1 || vals[0] != 127 {
		t.Fatalf("Y = %v, want [127]", vals)
	}
}

func TestONNXExecutorQOpsRejectWrongDType(t *testing.T) {
	model := qopModel(
		[]ONNXNode{{
			Name:       "mmi",
			OpType:     "MatMulInteger",
			Inputs:     []string{"A", "B"},
			Outputs:    []string{"Y"},
			Attributes: map[string]ONNXAttribute{},
			GoTorchOp:  onnxKernelMatMulInteger,
			Status:     StatusExperimental,
		}},
		[]ONNXValueInfo{
			{Name: "A", DType: dtype.Uint8, Shape: []int64{1, 1}, ShapeKnown: true},
			{Name: "B", DType: dtype.Int8, Shape: []int64{1, 1}, ShapeKnown: true},
		},
		[]ONNXValueInfo{{Name: "Y", DType: dtype.Int32, Shape: []int64{1, 1}, ShapeKnown: true}},
		map[string]*tensor.Tensor{},
	)
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	A := mustTensorU8(t, []uint8{1}, 1, 1)
	defer A.Close()
	B := mustTensorI8(t, []int8{1}, 1, 1)
	defer B.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"A": A, "B": B}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("uint8 A in MatMulInteger: got %v, want ErrUnsupportedDType", err)
	}
}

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
