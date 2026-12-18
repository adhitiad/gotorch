package shape

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestShapeNumel(t *testing.T) {
	a, err := New(2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	b, err := New(2, 0, 4)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		shape Shape
		want  int64
	}{{a, 24}, {b, 0}, {Scalar(), 1}}
	for _, tc := range cases {
		got, err := tc.shape.Numel()
		if err != nil || got != tc.want {
			t.Fatalf("Numel() = %d, %v; want %d", got, err, tc.want)
		}
	}
}

func TestShapeValidationAndCopy(t *testing.T) {
	if _, err := New(2, -1); err == nil {
		t.Fatal("negative dimension accepted")
	}
	s, err := New(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	dims := s.Dims()
	dims[0] = 99
	if got, _ := s.Dimension(0); got != 2 {
		t.Fatal("Dims exposed internal storage")
	}
	if _, err := s.Dimension(-1); err == nil {
		t.Fatal("negative axis accepted")
	}
}

func TestShapeDimsRefAndEqual(t *testing.T) {
	s, err := New(2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	// DimsRef returns the live backing slice (read-only borrow): length and
	// values match, and Scalar() yields an empty borrow.
	dims := s.DimsRef()
	if len(dims) != 3 || dims[0] != 2 || dims[1] != 3 || dims[2] != 4 {
		t.Fatalf("DimsRef() = %v, want [2 3 4]", dims)
	}
	if got := Scalar().DimsRef(); len(got) != 0 {
		t.Fatalf("Scalar().DimsRef() = %v, want empty", got)
	}
	// DimsEqual compares without allocating a copy.
	if !s.DimsEqual([]int64{2, 3, 4}) {
		t.Fatal("DimsEqual([2 3 4]) should be true")
	}
	if s.DimsEqual([]int64{2, 3}) {
		t.Fatal("DimsEqual([2 3]) should be false (rank mismatch)")
	}
	if s.DimsEqual([]int64{2, 3, 5}) {
		t.Fatal("DimsEqual([2 3 5]) should be false (value mismatch)")
	}
	if s.DimsEqual(nil) {
		t.Fatal("DimsEqual(nil) should be false for non-empty shape")
	}
	if !Scalar().DimsEqual(nil) {
		t.Fatal("Scalar().DimsEqual(nil) should be true")
	}
	if !Scalar().DimsEqual([]int64{}) {
		t.Fatal("Scalar().DimsEqual([]) should be true")
	}
}

func TestShapeDimsRefReadOnlyContract(t *testing.T) {
	s, err := New(5, 6)
	if err != nil {
		t.Fatal(err)
	}
	// Dims() copy stays independent of internal storage.
	copy := s.Dims()
	copy[0] = 7
	if got, _ := s.Dimension(0); got != 5 {
		t.Fatal("Dims() copy mutated internal storage")
	}
}

func TestShapeOverflow(t *testing.T) {
	_, err := New(math.MaxInt64, 2)
	if err == nil || err != errs.ErrShapeOverflow {
		t.Fatalf("got %v, want ErrShapeOverflow", err)
	}
}
