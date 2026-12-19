package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestTapeResetKeepsOperationsAndInvalidatesVariables pin kontrak Reset:
// node dilepas, operasi terdaftar dipertahankan, dan Variable lama ditolak
// walau id node sudah didaur ulang.
func TestTapeResetKeepsOperationsAndInvalidatesVariables(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	left, err := tape.NewVariable(resetTestTensor(t, 1, 2), false)
	if err != nil {
		t.Fatal(err)
	}
	right, err := tape.NewVariable(resetTestTensor(t, 3, 4), false)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := tape.Add(left, right)
	if err != nil {
		t.Fatal(err)
	}
	if tape.NodeCount() != 3 {
		t.Fatalf("NodeCount() = %d, want 3", tape.NodeCount())
	}
	if err := tape.Reset(); err != nil {
		t.Fatal(err)
	}
	if tape.NodeCount() != 0 {
		t.Fatalf("NodeCount() setelah Reset = %d, want 0", tape.NodeCount())
	}
	// Variable lama menjadi basi: id lama tidak boleh membaca node baru.
	if _, err := sum.Value(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Value() variable basi error = %v, want ErrInvalidState", err)
	}
	// Operasi tetap terdaftar setelah Reset: rekam graf baru tanpa register ulang.
	freshLeft, err := tape.NewVariable(resetTestTensor(t, 5, 6), false)
	if err != nil {
		t.Fatal(err)
	}
	freshRight, err := tape.NewVariable(resetTestTensor(t, 7, 8), false)
	if err != nil {
		t.Fatal(err)
	}
	freshSum, err := tape.Add(freshLeft, freshRight)
	if err != nil {
		t.Fatalf("Add setelah Reset: %v", err)
	}
	// Id sum baru sama dengan id sum lama (0..2 didaur ulang), tetapi Variable
	// lama tetap ditolak karena generasi berbeda.
	if _, err := sum.Value(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Value() variable basi setelah id daur ulang = %v, want ErrInvalidState", err)
	}
	value, err := freshSum.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	values, err := tensor.Read[float64](value)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 2 || values[0] != 12 || values[1] != 14 {
		t.Fatalf("nilai sum baru = %v, want [12 14]", values)
	}
}

func TestTapeResetRejectsClosedTape(t *testing.T) {
	tape := NewTape()
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if err := tape.Reset(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Reset tape tertutup error = %v, want ErrInvalidState", err)
	}
	var nilTape *Tape
	if err := nilTape.Reset(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Reset tape nil error = %v, want ErrInvalidArgument", err)
	}
}

// TestTapeBorrowedOutputsOwnsIndependentHandle pin mode output pinjaman:
// Tape memegang retain sendiri sehingga menutup handle pemanggil tidak
// membatalkan nilai node, dan mode default tetap menyalin dalam.
func TestTapeBorrowedOutputsOwnsIndependentHandle(t *testing.T) {
	for _, borrowed := range []bool{false, true} {
		tape := NewTape()
		if err := tape.SetBorrowedOutputs(borrowed); err != nil {
			t.Fatal(err)
		}
		if got := tape.BorrowedOutputs(); got != borrowed {
			t.Fatalf("BorrowedOutputs() = %v, want %v", got, borrowed)
		}
		left, err := tape.NewVariable(resetTestTensor(t, 1, 2), true)
		if err != nil {
			t.Fatal(err)
		}
		right, err := tape.NewVariable(resetTestTensor(t, 3, 4), true)
		if err != nil {
			t.Fatal(err)
		}
		output, err := tensor.From([]float64{4, 6}, 2)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := tape.Apply("add", []*Variable{left, right}, output)
		if err != nil {
			t.Fatal(err)
		}
		// Handle pemanggil ditutup: node tetap hidup karena Tape punya handle sendiri.
		if err := output.Close(); err != nil {
			t.Fatal(err)
		}
		value, err := sum.Value()
		if err != nil {
			t.Fatalf("borrowed=%v: Value() setelah handle pemanggil ditutup: %v", borrowed, err)
		}
		values, err := tensor.Read[float64](value)
		_ = value.Close()
		if err != nil {
			t.Fatal(err)
		}
		if len(values) != 2 || values[0] != 4 || values[1] != 6 {
			t.Fatalf("borrowed=%v: nilai = %v, want [4 6]", borrowed, values)
		}
		// Backward tetap berjalan pada kedua mode (mode pinjaman hanya
		// mengubah kepemilikan snapshot, bukan struktur graf).
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatalf("borrowed=%v: Backward: %v", borrowed, err)
		}
		if err := tape.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestTapeBorrowedOutputsRejectsClosedTape(t *testing.T) {
	tape := NewTape()
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if err := tape.SetBorrowedOutputs(true); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("SetBorrowedOutputs tape tertutup error = %v, want ErrInvalidState", err)
	}
	if tape.BorrowedOutputs() {
		t.Fatal("BorrowedOutputs() pada tape tertutup = true, want false")
	}
}

// TestTapeBorrowedOutputsMutationVisibility mem-pin trade-off terdokumentasi:
// mode default menyimpan salinan dalam (mutasi output pemanggil tidak terlihat),
// sedangkan mode pinjaman berbagi storage (mutasi terlihat). Mode pinjaman
// hanya benar bila pemanggil tidak memutasi output setelah Apply.
func TestTapeBorrowedOutputsMutationVisibility(t *testing.T) {
	for _, borrowed := range []bool{false, true} {
		tape := NewTape()
		if err := tape.SetBorrowedOutputs(borrowed); err != nil {
			t.Fatal(err)
		}
		left, err := tape.NewVariable(resetTestTensor(t, 1), false)
		if err != nil {
			t.Fatal(err)
		}
		output, err := tensor.From([]float64{1, 2}, 2)
		if err != nil {
			t.Fatal(err)
		}
		node, err := tape.Apply("add", []*Variable{left, left}, output)
		if err != nil {
			t.Fatal(err)
		}
		// Mutasi lewat handle pemanggil setelah Apply.
		if err := tensor.Write(output, []float64{9, 9}); err != nil {
			t.Fatal(err)
		}
		value, err := node.Value()
		if err != nil {
			t.Fatal(err)
		}
		values, err := tensor.Read[float64](value)
		_ = value.Close()
		if err != nil {
			t.Fatal(err)
		}
		want := []float64{1, 2}
		if borrowed {
			want = []float64{9, 9}
		}
		for i := range want {
			if values[i] != want[i] {
				t.Fatalf("borrowed=%v: values = %v, want %v", borrowed, values, want)
			}
		}
		if err := output.Close(); err != nil {
			t.Fatal(err)
		}
		if err := tape.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func resetTestTensor(t *testing.T, values ...float64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, int64(len(values)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}
