package sparse

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Bug hunt H3: produk dimensi yang overflow harus ditolak sebagai
// ErrShapeOverflow, bukan membungkus menjadi negatif/kecil lalu
// mengalokasikan atau membandingkan panjang yang salah.
func TestBughuntSparseDimensionProductOverflow(t *testing.T) {
	csr, err := NewCSR([2]int64{1, 1}, []int64{0, 1}, []int64{0}, []float64{1}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	// k*n overflow dengan k yang cocok dengan cols: harus
	// ErrShapeOverflow eksplisit, bukan perbandingan panjang yang
	// membungkus.
	wide, err := NewCSR([2]int64{1, 2}, []int64{0, 0}, nil, nil, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := wide.MatMulDense(nil, 2, math.MaxInt64); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("MatMulDense k*n overflow err=%v, want ErrShapeOverflow", err)
	}
	// rows*n overflow dengan k*n yang muat: shape [2,1], k=1, n=MaxInt64.
	tall, err := NewCSR([2]int64{2, 1}, []int64{0, 0, 0}, nil, nil, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := tall.MatMulDense(nil, 1, math.MaxInt64); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("MatMulDense rows*n overflow err=%v, want ErrShapeOverflow", err)
	}
	if _, _, err := wide.MatMulDenseBackward(nil, 2, math.MaxInt64, nil); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("MatMulDenseBackward k*n overflow err=%v, want ErrShapeOverflow", err)
	}
	_ = csr

	// COO dengan rows = MaxInt64: ToCSR tidak boleh membuat rowPtr
	// berukuran rows+1 yang membungkus negatif.
	coo, err := NewCOO([]int64{math.MaxInt64, 1}, []int64{0, 0}, []float64{1}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := coo.ToCSR(); err == nil {
		t.Fatal("ToCSR with MaxInt64 rows accepted, want overflow error")
	}
}
