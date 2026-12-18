package inference

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestInferenceStepPoolReusesRegistration pin kontrak step inferensi:
// tape daur ulang mempertahankan registrasi nn dan mode output pinjaman,
// node langkah sebelumnya dilepas, dan Variable lama menjadi basi.
func TestInferenceStepPoolReusesRegistration(t *testing.T) {
	step, err := acquireInferenceStep()
	if err != nil {
		t.Fatal(err)
	}
	if !step.tape.BorrowedOutputs() {
		t.Fatal("acquireInferenceStep tidak mengaktifkan mode output pinjaman")
	}
	left, err := step.tape.NewVariable(mustInferenceTensor(t, 1, 2), false)
	if err != nil {
		t.Fatal(err)
	}
	right, err := step.tape.NewVariable(mustInferenceTensor(t, 3, 4), false)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := step.tape.Add(left, right)
	if err != nil {
		t.Fatalf("Add setelah acquire: %v", err)
	}
	if step.tape.NodeCount() == 0 {
		t.Fatal("NodeCount() = 0 setelah merekam node")
	}
	releaseInferenceStep(step)
	// Variable lama basi setelah step kembali ke pool.
	if _, err := sum.Value(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Value() setelah release error = %v, want ErrInvalidState", err)
	}
	// Ambil lagi: node kosong, registrasi nn dan mode pinjaman tetap ada.
	reacquired, err := acquireInferenceStep()
	if err != nil {
		t.Fatal(err)
	}
	defer releaseInferenceStep(reacquired)
	if reacquired.tape.NodeCount() != 0 {
		t.Fatalf("NodeCount() tape daur ulang = %d, want 0", reacquired.tape.NodeCount())
	}
	if !reacquired.tape.BorrowedOutputs() {
		t.Fatal("mode output pinjaman hilang setelah daur ulang")
	}
	input, err := reacquired.tape.NewVariable(mustInferenceTensor(t, 1, 2), false)
	if err != nil {
		t.Fatal(err)
	}
	output := mustInferenceTensor(t, 1, 2)
	if _, err := reacquired.tape.Apply("nn.relu", []*autograd.Variable{input}, output); err != nil {
		t.Fatalf("nn.relu setelah daur ulang (registrasi harus bertahan): %v", err)
	}
}

// TestInferenceStepPoolReusesBuffers membuktikan buffer aktivasi didaur ulang
// oleh memory.Pool milik step, bukan dialokasikan baru setiap kali.
func TestInferenceStepPoolReusesBuffers(t *testing.T) {
	step, err := acquireInferenceStep()
	if err != nil {
		t.Fatal(err)
	}
	defer releaseInferenceStep(step)
	first, err := tensor.NewTensorWithAllocator(step.pool, dtype.Float64, 64)
	if err != nil {
		t.Fatal(err)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	second, err := tensor.NewTensorWithAllocator(step.pool, dtype.Float64, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()
	stats := step.pool.Stats()
	if stats.Reuses == 0 {
		t.Fatalf("tidak ada buffer dipakai ulang: %+v", stats)
	}
	if stats.ActiveBuffers != 1 {
		t.Fatalf("ActiveBuffers = %d, want 1", stats.ActiveBuffers)
	}
}

func mustInferenceTensor(t *testing.T, values ...float64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, int64(len(values)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}
