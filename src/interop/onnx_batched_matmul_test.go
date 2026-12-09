// Fallback MatMul batched pada ONNXExecutor (T25.6): backend utama yang
// hanya mendukung rank-2 (meniru batasan BLAS/SIMD saat ini) tidak boleh
// menggagalkan node MatMul rank>=3; executor jatuh ke referensi Pure Go
// secara eksplisit dan terhitung lewat FallbackCount.
package interop

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// rank2OnlyExecutorBackend meniru backend yang hanya mendukung MatMul
// rank-2 (seperti OpenBLAS saat ini); rank-2 didelegasikan ke referensi.
type rank2OnlyExecutorBackend struct{ ref compute.Backend }

func (f *rank2OnlyExecutorBackend) Name() string { return "fake-rank2" }
func (f *rank2OnlyExecutorBackend) Kind() compute.BackendKind {
	return compute.BackendBLAS
}
func (f *rank2OnlyExecutorBackend) Supports(spec compute.KernelSpec, call compute.Invocation) bool {
	if spec.Operation != compute.OpMatMul {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.Shape().Rank() != 2 {
			return false
		}
	}
	return f.ref.Supports(spec, call)
}
func (f *rank2OnlyExecutorBackend) Execute(ctx context.Context, spec compute.KernelSpec, call compute.Invocation) error {
	return f.ref.Execute(ctx, spec, call)
}

func newMatMulModel(t *testing.T, xDims, wDims, yDims []int64, wValues []float32) *ONNXModel {
	t.Helper()
	w, err := tensor.NewTensor(dtype.Float32, wDims...)
	if err != nil {
		t.Fatalf("NewTensor(w): %v", err)
	}
	if err := tensor.Write(w, wValues); err != nil {
		t.Fatalf("Write(w): %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })
	return &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "test-batched-matmul",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: xDims, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y", DType: dtype.Float32, Shape: yDims, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "mm",
				OpType:     "MatMul",
				Inputs:     []string{"x", "w"},
				Outputs:    []string{"y"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  compute.OpMatMul,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{"w": w},
		limits:       DefaultONNXLimits(),
	}
}

func makeFloatTensor(t *testing.T, dims []int64, values []float32) *tensor.Tensor {
	t.Helper()
	tensorValue, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(tensorValue, values); err != nil {
		t.Fatalf("Write: %v", err)
	}
	return tensorValue
}

func TestONNXExecutorBatchedMatMulFallsBackToReference(t *testing.T) {
	model := newMatMulModel(t, []int64{2, 2, 3}, []int64{2, 3, 2}, []int64{2, 2, 2},
		[]float32{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1})
	backend := &rank2OnlyExecutorBackend{ref: compute.NewReferenceCPUBackend()}
	executor, err := NewONNXExecutor(model, backend)
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x := makeFloatTensor(t, []int64{2, 2, 3}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run batched via fallback: %v", err)
	}
	defer closeOutputs(outputs)
	// Batch 0: [[1,2,3],[4,5,6]] @ [[1,0],[0,1],[1,1]] = [[4,5],[10,11]]
	// Batch 1: [[7,8,9],[10,11,12]] @ [[2,0],[0,2],[1,-1]] = [[23,7],[32,10]]
	want := []float32{4, 5, 10, 11, 23, 7, 32, 10}
	if got := readOutput(t, outputs); !equalFloat32(got, want) {
		t.Fatalf("batched output = %v, want %v", got, want)
	}
	if got := executor.FallbackCount(); got != 1 {
		t.Fatalf("FallbackCount = %d, want 1", got)
	}

	outputs2, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run kedua: %v", err)
	}
	defer closeOutputs(outputs2)
	if got := executor.FallbackCount(); got != 2 {
		t.Fatalf("FallbackCount setelah Run kedua = %d, want 2", got)
	}
}

func TestONNXExecutorRank2MatMulUsesPrimaryBackend(t *testing.T) {
	model := newMatMulModel(t, []int64{2, 3}, []int64{3, 2}, []int64{2, 2},
		[]float32{7, 8, 9, 10, 11, 12})
	backend := &rank2OnlyExecutorBackend{ref: compute.NewReferenceCPUBackend()}
	executor, err := NewONNXExecutor(model, backend)
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x := makeFloatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run rank2: %v", err)
	}
	defer closeOutputs(outputs)
	if got, want := readOutput(t, outputs), []float32{58, 64, 139, 154}; !equalFloat32(got, want) {
		t.Fatalf("rank2 output = %v, want %v", got, want)
	}
	if got := executor.FallbackCount(); got != 0 {
		t.Fatalf("FallbackCount = %d, want 0 (backend utama mendukung)", got)
	}
}

func TestONNXExecutorBatchedMatMulShapeErrorNoFallback(t *testing.T) {
	// Inferensi bentuk executor menolak bentuk tak kompatibel lebih dulu;
	// tidak ada fallback yang dapat menyembunyikan kesalahan tersebut.
	model := newMatMulModel(t, []int64{2, 2, 3}, []int64{2, 4, 2}, []int64{2, 2, 2},
		make([]float32, 16))
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x := makeFloatTensor(t, []int64{2, 2, 3}, make([]float32, 12))
	defer x.Close()
	// Inferensi bentuk executor sendiri menolak ketidakcocokan dimensi
	// dalam sebelum dispatch compute; fallback tidak boleh menyembunyikannya.
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Run bentuk salah: got %v, want ErrInvalidArgument", err)
	}
	if got := executor.FallbackCount(); got != 0 {
		t.Fatalf("FallbackCount = %d, want 0", got)
	}
}
