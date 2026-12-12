package sparse

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestBughuntCOOToDenseRejectsHugeShape(t *testing.T) {
	c := COO{Shape: []int64{1 << 50}, DType: dtype.Float64}
	if _, _, err := c.ToDense(); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("ToDense huge error = %v, want ErrResourceExhausted", err)
	}
}

func TestBughuntCOOToCSRRejectsHugeRows(t *testing.T) {
	c, err := NewCOO([]int64{1 << 40, 1}, []int64{0, 0}, []float64{1}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.ToCSR(); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("ToCSR huge rows error = %v, want ErrShapeOverflow", err)
	}
}

func TestBughuntCSRMatMulDenseRejectsHugeOutput(t *testing.T) {
	c := CSR{
		Shape:  [2]int64{1_000_000, 0},
		RowPtr: make([]int64, 1_000_001),
		DType:  dtype.Float64,
	}
	if _, _, err := c.MatMulDense(nil, 0, 1_000_000_000_000); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("MatMulDense huge error = %v, want ErrResourceExhausted", err)
	}
}
