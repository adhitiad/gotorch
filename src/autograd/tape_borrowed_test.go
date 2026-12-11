package autograd

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestNewVariableBorrowedRetainsStorage mempin semantik borrowed leaf:
// menutup tensor asal tidak membatalkan leaf (retain menahan storage),
// dan nilai leaf tetap terbaca benar.
func TestNewVariableBorrowedRetainsStorage(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	src, err := numberTensor(dtype.Float64, []float64{1, -2}, int64(2))
	if err != nil {
		t.Fatal(err)
	}
	v, err := tape.NewVariableBorrowed(src, true)
	if err != nil {
		t.Fatalf("NewVariableBorrowed: %v", err)
	}
	_ = src.Close()
	val, err := v.Value()
	if err != nil {
		t.Fatalf("Value sesudah asal ditutup: %v", err)
	}
	defer val.Close()
	values, err := tensor.Read[float64](val)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 2 || values[0] != 1 || values[1] != -2 {
		t.Fatalf("values = %v, want [1 -2]", values)
	}
}
