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

func TestONNXExecutorQuantizeLinearEmptyScale(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-empty-scale",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_q", DType: dtype.Int8, Shape: []int64{2}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "quantize",
				OpType:     "QuantizeLinear",
				Inputs:     []string{"x", "scale"},
				Outputs:    []string{"y_q"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  compute.OpMul,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	scale, err := tensor.NewTensor(dtype.Float32, 0)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	model.initializers["scale"] = scale

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x, err := tensor.NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(x, []float32{1, 2}); err != nil {
		t.Fatalf("Write x: %v", err)
	}
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty scale: got %v, want ErrInvalidArgument", err)
	}
}

func TestNewONNXExecutorRejectsDynamicShape(t *testing.T) {
	model := newTestONNXModelAdd()
	model.Inputs[0].Shape[0] = -1
	if _, err := NewONNXExecutor(model, testCPUBackend{}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("dynamic shape declaration: got %v, want ErrUnsupportedOperation", err)
	}
}

func TestONNXExecutorRejectsControlFlow(t *testing.T) {
	for _, op := range []string{"If", "Loop", "Scan"} {
		model := &ONNXModel{
			IRVersion: 8,
			Opsets:    map[string]int64{"": 13},
			Name:      "cf-test",
			Inputs: []ONNXValueInfo{
				{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
			},
			Outputs: []ONNXValueInfo{
				{Name: "y", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
			},
			Nodes: []ONNXNode{
				{
					Name:       "cf",
					OpType:     op,
					Inputs:     []string{"x"},
					Outputs:    []string{"y"},
					Attributes: map[string]ONNXAttribute{},
					Status:     StatusExperimental,
				},
			},
			initializers: map[string]*tensor.Tensor{},
			limits:       DefaultONNXLimits(),
		}
		executor, err := NewONNXExecutor(model, testCPUBackend{})
		if err != nil {
			t.Fatalf("NewONNXExecutor %s: %v", op, err)
		}
		x, err := tensor.NewTensor(dtype.Float32, 2)
		if err != nil {
			t.Fatalf("NewTensor: %v", err)
		}
		if err := tensor.Write(x, []float32{1, 2}); err != nil {
			t.Fatalf("Write x: %v", err)
		}
		if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("control flow %s: got %v, want ErrUnsupportedOperation", op, err)
		}
		_ = executor.Close()
		_ = x.Close()
	}
}

// TestONNXExecutorComputeOpsParity menjalankan seluruh operator float yang
// dipromosikan registry eksekusi (kernel compute) melalui ONNXExecutor
// dengan backend referensi Pure Go dan membandingkannya dengan nilai
// referensi yang dihitung manual dalam tes. Ini adalah bukti paritas
// untuk butir Definition of Done T14.7 ("every promoted operation").
func TestONNXExecutorComputeOpsParity(t *testing.T) {
	cases := []struct {
		name    string
		op      string
		x       []float32
		xDims   []int64
		w       []float32
		wDims   []int64
		outDims []int64
		want    []float32
	}{
		{"Neg", "Neg", []float32{1, -2, 3}, []int64{3}, nil, nil, []int64{3}, []float32{-1, 2, -3}},
		{"Exp", "Exp", []float32{0, 1, -1}, []int64{3}, nil, nil, []int64{3}, []float32{1, math.E, 1 / math.E}},
		{"Log", "Log", []float32{1, math.E, 2.718281828}, []int64{3}, nil, nil, []int64{3}, []float32{0, 1, 1}},
		{"Sigmoid", "Sigmoid", []float32{0, 2, -2}, []int64{3}, nil, nil, []int64{3}, []float32{0.5, 0.8807970779778823, 0.11920292202211755}},
		{"Tanh", "Tanh", []float32{0, 1, -1}, []int64{3}, nil, nil, []int64{3}, []float32{0, 0.7615941559557649, -0.7615941559557649}},
		{"Sub", "Sub", []float32{5, 3}, []int64{2}, []float32{1, 4}, []int64{2}, []int64{2}, []float32{4, -1}},
		{"Div", "Div", []float32{8, 9}, []int64{2}, []float32{2, 3}, []int64{2}, []int64{2}, []float32{4, 3}},
		{"MatMul", "MatMul", []float32{1, 2, 3, 4, 5, 6}, []int64{2, 3}, []float32{7, 8, 9, 10, 11, 12}, []int64{3, 2}, []int64{2, 2}, []float32{58, 64, 139, 154}},
		{"MatMulBatched", "MatMul", []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int64{2, 2, 3}, []float32{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}, []int64{2, 3, 2}, []int64{2, 2, 2}, []float32{58, 64, 139, 154, 364, 388, 499, 532}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nodeInputs := []string{"x"}
			inits := map[string]*tensor.Tensor{}
			if tc.w != nil {
				nodeInputs = append(nodeInputs, "w")
				w, err := tensor.From(tc.w, tc.wDims...)
				if err != nil {
					t.Fatalf("tensor.From w: %v", err)
				}
				defer w.Close()
				inits["w"] = w
			}
			model := &ONNXModel{
				IRVersion: 8,
				Opsets:    map[string]int64{"": 13},
				Name:      "parity-" + tc.name,
				Inputs: []ONNXValueInfo{
					{Name: "x", DType: dtype.Float32, Shape: tc.xDims, ShapeKnown: true},
				},
				Outputs: []ONNXValueInfo{
					{Name: "y", DType: dtype.Float32, Shape: tc.outDims, ShapeKnown: true},
				},
				Nodes: []ONNXNode{
					{
						Name:       "n",
						OpType:     tc.op,
						Inputs:     nodeInputs,
						Outputs:    []string{"y"},
						Attributes: map[string]ONNXAttribute{},
						Status:     StatusExperimental,
					},
				},
				initializers: inits,
				limits:       DefaultONNXLimits(),
			}
			executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
			if err != nil {
				t.Fatalf("NewONNXExecutor: %v", err)
			}
			defer executor.Close()
			x, err := tensor.From(tc.x, tc.xDims...)
			if err != nil {
				t.Fatalf("tensor.From x: %v", err)
			}
			defer x.Close()
			outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
			if err != nil {
				t.Fatalf("Run %s: %v", tc.op, err)
			}
			got, err := tensor.Read[float32](outputs["y"])
			if err != nil {
				t.Fatalf("Read y: %v", err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("%s: got %d values, want %d", tc.op, len(got), len(tc.want))
			}
			for i := range tc.want {
				if math.Abs(float64(got[i]-tc.want[i])) > 1e-5 {
					t.Fatalf("%s[%d] = %v, want %v (tol 1e-5)", tc.op, i, got[i], tc.want[i])
				}
			}
		})
	}
}
