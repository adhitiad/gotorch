package sparse

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestCOOValidate(t *testing.T) {
	c := COO{Shape: []int64{2, 3}, Indices: []int64{0, 1, 1, 2}, Values: []float64{1, 2}, DType: dtype.Float32}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if c.NNZ() != 2 {
		t.Fatalf("nnz=%d", c.NNZ())
	}

	bad := COO{Shape: []int64{2, 3}, Indices: []int64{0, 3}, Values: []float64{1}, DType: dtype.Float32}
	if err := bad.Validate(); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("err=%v", err)
	}
}

func TestCSRValidate(t *testing.T) {
	c := CSR{Shape: [2]int64{2, 3}, RowPtr: []int64{0, 1, 2}, ColIndices: []int64{1, 2}, Values: []float64{1, 2}, DType: dtype.Float64}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if c.NNZ() != 2 {
		t.Fatalf("nnz=%d", c.NNZ())
	}

	bad := CSR{Shape: [2]int64{2, 3}, RowPtr: []int64{0, 2, 1}, ColIndices: []int64{1, 2}, Values: []float64{1, 2}, DType: dtype.Float64}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}

func TestCOOCanonicalAndCoalesce(t *testing.T) {
	c := COO{Shape: []int64{2, 2}, Indices: []int64{1, 0, 0, 1, 0, 1}, Values: []float64{3, 1, 2}, DType: dtype.Float32}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if c.IsSorted() {
		t.Fatal("expected unsorted")
	}
	if !c.HasDuplicates() {
		t.Fatal("expected duplicates")
	}
	if err := c.ValidateCanonical(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}

	coalesced, err := c.Coalesce()
	if err != nil {
		t.Fatal(err)
	}
	if err := coalesced.ValidateCanonical(); err != nil {
		t.Fatal(err)
	}
	if coalesced.NNZ() != 2 {
		t.Fatalf("nnz=%d", coalesced.NNZ())
	}
	if coalesced.Values[0] != 3 || coalesced.Values[1] != 3 {
		t.Fatalf("values=%v", coalesced.Values)
	}
}

func TestCSREmptyRowsAndCanonical(t *testing.T) {
	// row 1 empty
	c := CSR{Shape: [2]int64{3, 3}, RowPtr: []int64{0, 1, 1, 2}, ColIndices: []int64{0, 2}, Values: []float64{1, 2}, DType: dtype.Float64}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if err := c.ValidateCanonical(); err != nil {
		t.Fatal(err)
	}

	unsorted := CSR{Shape: [2]int64{1, 3}, RowPtr: []int64{0, 2}, ColIndices: []int64{2, 1}, Values: []float64{1, 2}, DType: dtype.Float64}
	if err := unsorted.Validate(); err != nil {
		t.Fatal(err)
	}
	if err := unsorted.ValidateCanonical(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}

	dup := CSR{Shape: [2]int64{1, 3}, RowPtr: []int64{0, 2}, ColIndices: []int64{1, 1}, Values: []float64{1, 2}, DType: dtype.Float64}
	if err := dup.ValidateCanonical(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}

func TestCOOOverflow(t *testing.T) {
	// rank*nnz overflow guard
	c := COO{Shape: []int64{2, 2}, Indices: make([]int64, 4), Values: []float64{1, 2}, DType: dtype.Float32}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestCOOCSRConversionAndDense(t *testing.T) {
	coo, err := NewCOO([]int64{2, 3}, []int64{0, 1, 1, 2, 0, 1}, []float64{1, 2, 3}, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	csr, err := coo.ToCSR()
	if err != nil {
		t.Fatal(err)
	}
	if err := csr.ValidateCanonical(); err != nil {
		t.Fatal(err)
	}
	dense, shape, err := csr.ToDense()
	if err != nil {
		t.Fatal(err)
	}
	if shape[0] != 2 || shape[1] != 3 {
		t.Fatalf("shape=%v", shape)
	}
	want := []float64{0, 4, 0, 0, 0, 2} // (0,1) coalesced 1+3
	for i := range want {
		if dense[i] != want[i] {
			t.Fatalf("dense=%v want=%v", dense, want)
		}
	}
	back, err := csr.ToCOO()
	if err != nil {
		t.Fatal(err)
	}
	if back.NNZ() != 2 {
		t.Fatalf("nnz=%d", back.NNZ())
	}
}

func TestSparseSerialization(t *testing.T) {
	coo, err := NewCOO([]int64{2, 2}, []int64{0, 1, 1, 0}, []float64{5, 6}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	b, err := coo.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	var decoded COO
	if err := decoded.UnmarshalBinary(b); err != nil {
		t.Fatal(err)
	}
	if err := decoded.Validate(); err != nil {
		t.Fatal(err)
	}
	if decoded.NNZ() != 2 || decoded.Values[1] != 6 {
		t.Fatalf("decoded=%+v", decoded)
	}

	csr, err := coo.ToCSR()
	if err != nil {
		t.Fatal(err)
	}
	cb, err := csr.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	var dcsr CSR
	if err := dcsr.UnmarshalBinary(cb); err != nil {
		t.Fatal(err)
	}
	if err := dcsr.ValidateCanonical(); err != nil {
		t.Fatal(err)
	}
}

func TestSparseScale(t *testing.T) {
	coo, _ := NewCOO([]int64{2}, []int64{1}, []float64{2}, dtype.Float32)
	s, err := coo.Scale(3)
	if err != nil {
		t.Fatal(err)
	}
	if s.Values[0] != 6 {
		t.Fatalf("got=%v", s.Values[0])
	}
}

func TestCSRMatMulDenseAndGradients(t *testing.T) {
	// A (2x3) sparse:
	// [1 0 2]
	// [0 3 0]
	csr, err := NewCSR([2]int64{2, 3}, []int64{0, 2, 3}, []int64{0, 2, 1}, []float64{1, 2, 3}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	B := []float64{1, 2, 3, 4, 5, 6} // 3x2
	out, shape, err := csr.MatMulDense(B, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if shape != [2]int64{2, 2} {
		t.Fatalf("shape=%v", shape)
	}
	want := []float64{11, 14, 9, 12}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("out=%v want=%v", out, want)
		}
	}

	gradOut := []float64{1, 0, 0, 1}
	gradB, gradVals, err := csr.MatMulDenseBackward(B, 3, 2, gradOut)
	if err != nil {
		t.Fatal(err)
	}
	// gradB = A^T * gradOut
	wantGB := []float64{1, 0, 0, 3, 2, 0}
	for i := range wantGB {
		if gradB[i] != wantGB[i] {
			t.Fatalf("gradB=%v want=%v", gradB, wantGB)
		}
	}
	// gradVals per nnz position: [ (0,0)=1*1+0*2=1, (0,2)=1*5+0*6=5, (1,1)=0*3+1*4=4 ]
	wantGV := []float64{1, 5, 4}
	for i := range wantGV {
		if gradVals[i] != wantGV[i] {
			t.Fatalf("gradVals=%v want=%v", gradVals, wantGV)
		}
	}

	// finite difference check for values
	eps := 1e-6
	for i := range csr.Values {
		orig := csr.Values[i]
		csr.Values[i] = orig + eps
		p, _, _ := csr.MatMulDense(B, 3, 2)
		csr.Values[i] = orig - eps
		m, _, _ := csr.MatMulDense(B, 3, 2)
		csr.Values[i] = orig
		num := 0.0
		for j := range p {
			num += (p[j] - m[j]) / (2 * eps) * gradOut[j]
		}
		if math.Abs(num-gradVals[i]) > 1e-5 {
			t.Fatalf("fd val %d got=%v want=%v", i, num, gradVals[i])
		}
	}
	// finite difference check for dense
	for i := range B {
		orig := B[i]
		B[i] = orig + eps
		p, _, _ := csr.MatMulDense(B, 3, 2)
		B[i] = orig - eps
		m, _, _ := csr.MatMulDense(B, 3, 2)
		B[i] = orig
		num := 0.0
		for j := range p {
			num += (p[j] - m[j]) / (2 * eps) * gradOut[j]
		}
		if math.Abs(num-gradB[i]) > 1e-5 {
			t.Fatalf("fd B %d got=%v want=%v", i, num, gradB[i])
		}
	}
}
