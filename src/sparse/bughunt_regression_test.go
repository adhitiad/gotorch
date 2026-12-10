package sparse

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Baris sangat besar (bukan hanya tepat MaxInt64) harus ditolak
// ErrShapeOverflow sebelum make([]int64, rows+1) yang panik.
func TestBughuntToCSRHugeRows(t *testing.T) {
	c, err := NewCOO([]int64{1 << 62, 1}, []int64{0, 0}, []float64{1}, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.ToCSR(); err == nil {
		t.Fatal("ToCSR dengan 2^62 baris diterima, want ErrShapeOverflow")
	}
}
