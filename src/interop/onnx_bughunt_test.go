package interop

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestONNXExecutorBroadcastRespectOutputElementLimit mempin
// bug-hunt C1: bentuk output hasil broadcast pada waktu eksekusi
// harus tunduk pada MaxElements yang sama dengan pemeriksaan
// parse-time; dua input kecil berbentuk komplementer tidak boleh
// memaksa alokasi tak terbatas.
func TestONNXExecutorBroadcastRespectOutputElementLimit(t *testing.T) {
	model := newTestONNXModelAdd()
	model.limits.MaxElements = 100_000
	model.Inputs[0].Shape = []int64{1000, 1}
	model.Outputs[0].ShapeKnown = false
	model.Outputs[0].Shape = nil

	w, err := tensor.NewTensor(dtype.Float32, 1, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	model.initializers["w"] = w

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x, err := tensor.NewTensor(dtype.Float32, 1000, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()

	// Output broadcast [1000,1000] = 1e6 elemen > batas 1e5.
	_, err = executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if !IsResourceLimit(err) {
		t.Fatalf("Run broadcast raksasa: %v, want ResourceLimitError", err)
	}
}
