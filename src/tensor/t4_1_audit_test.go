package tensor

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

// TestT4_1ChainedViews memverifikasi rantai view mempertahankan aliasing,
// offset, dan lifecycle handle independen.
func TestT4_1ChainedViews(t *testing.T) {
	src, err := From([]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	// Slice -> Transpose -> Narrow -> Select
	sliced, err := src.Slice(0, 0, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer sliced.Close()

	transposed, err := sliced.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer transposed.Close()

	narrowed, err := transposed.Narrow(0, 1, 2) // rows 1..2 of transposed [4,3]
	if err != nil {
		t.Fatal(err)
	}
	defer narrowed.Close()

	selected, err := narrowed.Select(1, 2) // column 2 -> [2]
	if err != nil {
		t.Fatal(err)
	}
	defer selected.Close()

	got, err := Read[int32](selected)
	if err != nil {
		t.Fatal(err)
	}
	want := []int32{10, 11}
	if len(got) != len(want) {
		t.Fatalf("len=%d want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}

	// Mutasi melalui view rantai harus terlihat di source.
	if err := Set[int32](selected, 99, 0); err != nil {
		t.Fatal(err)
	}
	v, err := At[int32](src, 2, 1)
	if err != nil || v != 99 {
		t.Fatalf("alias got (%d,%v) want (99,nil)", v, err)
	}

	// Menutup source tidak boleh mematikan view yang masih retained.
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	if got2, err := At[int32](selected, 0); err != nil || got2 != 99 {
		t.Fatalf("after source close got (%d,%v)", got2, err)
	}
}

// TestT4_1ZeroValueTensor memastikan zero value Tensor aman dan deterministik.
func TestT4_1ZeroValueTensor(t *testing.T) {
	var z Tensor
	if z.Valid() {
		t.Fatal("zero value should be invalid")
	}
	if err := z.Close(); err != nil {
		t.Fatalf("Close zero value: %v", err)
	}
	if err := z.Close(); err != nil {
		t.Fatalf("Close zero value twice: %v", err)
	}
	if _, err := z.Metadata(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Metadata err=%v", err)
	}
	if _, err := z.Retain(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Retain err=%v", err)
	}
	if _, _, err := z.Storage(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Storage err=%v", err)
	}
	if _, err := z.Copy(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Copy err=%v", err)
	}
	if _, err := z.Contiguous(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Contiguous err=%v", err)
	}
	if got := z.String(); got != "Tensor{valid=false}" {
		t.Fatalf("String=%q", got)
	}
}

// TestT4_1InvalidReceivers memastikan receiver nil ditolak secara konsisten.
func TestT4_1InvalidReceivers(t *testing.T) {
	var n *Tensor
	cases := []struct {
		name string
		fn   func() error
	}{
		{"Metadata", func() error { _, err := n.Metadata(); return err }},
		{"Storage", func() error { _, _, err := n.Storage(); return err }},
		{"Retain", func() error { _, err := n.Retain(); return err }},
		{"Copy", func() error { _, err := n.Copy(); return err }},
		{"Contiguous", func() error { _, err := n.Contiguous(); return err }},
		{"Slice", func() error { _, err := n.Slice(0, 0, 1, 1); return err }},
		{"Narrow", func() error { _, err := n.Narrow(0, 0, 1); return err }},
		{"Select", func() error { _, err := n.Select(0, 0); return err }},
		{"Reshape", func() error { _, err := n.Reshape(1); return err }},
		{"Transpose", func() error { _, err := n.Transpose(); return err }},
		{"BroadcastTo", func() error { _, err := n.BroadcastTo(1); return err }},
		{"ByteOffset", func() error { _, err := n.ByteOffset(0); return err }},
		{"Read", func() error { _, err := Read[int32](n); return err }},
		{"Write", func() error { return Write[int32](n, []int32{1}) }},
		{"At", func() error { _, err := At[int32](n, 0); return err }},
		{"Set", func() error { return Set[int32](n, 1, 0) }},
	}
	for _, tc := range cases {
		if err := tc.fn(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s err=%v", tc.name, err)
		}
	}
	if err := n.Close(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Close err=%v", err)
	}
	if got := n.String(); got != "Tensor{nil}" {
		t.Fatalf("String=%q", got)
	}
}

// TestT4_1ClosedTensorViews memastikan operasi pada tensor tertutup ditolak.
func TestT4_1ClosedTensorViews(t *testing.T) {
	src, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	checks := []struct {
		name string
		fn   func() error
	}{
		{"Slice", func() error { _, err := src.Slice(0, 0, 1, 1); return err }},
		{"Narrow", func() error { _, err := src.Narrow(0, 0, 1); return err }},
		{"Select", func() error { _, err := src.Select(0, 0); return err }},
		{"Reshape", func() error { _, err := src.Reshape(4); return err }},
		{"Transpose", func() error { _, err := src.Transpose(); return err }},
		{"BroadcastTo", func() error { _, err := src.BroadcastTo(2, 2); return err }},
		{"Contiguous", func() error { _, err := src.Contiguous(); return err }},
	}
	for _, tc := range checks {
		if err := tc.fn(); !errors.Is(err, errs.ErrInvalidState) {
			t.Fatalf("%s err=%v", tc.name, err)
		}
	}
}

// TestT4_1EmptyAndScalarViews mencakup dimensi kosong dan scalar/rank-0.
func TestT4_1EmptyAndScalarViews(t *testing.T) {
	empty, err := NewTensor(dtype.Float32, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	meta, err := empty.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if n, err := meta.Numel(); err != nil || n != 0 {
		t.Fatalf("empty numel n=%d err=%v", n, err)
	}
	tr, err := empty.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	if got := tr.String(); got == "" || got == "Tensor{nil}" || got == "Tensor{valid=false}" {
		t.Fatalf("unexpected String=%q", got)
	}

	scalar, err := From([]int32{42})
	if err != nil {
		t.Fatal(err)
	}
	defer scalar.Close()
	b, err := scalar.BroadcastTo(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := Write(b, []int32{1, 2, 3, 4}); !errors.Is(err, errs.ErrOverlappingWrite) {
		t.Fatalf("broadcast bulk write err=%v", err)
	}
	if err := Set[int32](b, 7, 1, 0); err != nil {
		t.Fatal(err)
	}
	v, err := At[int32](scalar)
	if err != nil || v != 7 {
		t.Fatalf("scalar got (%d,%v)", v, err)
	}
}

// TestT4_1OverlappingAndZeroStrideGuarantees memverifikasi kontrak alias.
func TestT4_1OverlappingAndZeroStrideGuarantees(t *testing.T) {
	base, err := From([]int32{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	b, err := base.BroadcastTo(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()

	meta, err := b.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if !meta.hasOverlappingElements() {
		t.Fatal("broadcast should be overlapping")
	}
	if err := Write(b, []int32{1, 2, 3, 4, 5, 6}); !errors.Is(err, errs.ErrOverlappingWrite) {
		t.Fatalf("bulk write err=%v", err)
	}
	// Set eksplisit pada satu indeks logis tetap terdefinisi.
	if err := Set[int32](b, 9, 2, 1); err != nil {
		t.Fatal(err)
	}
	for _, row := range []int64{0, 1, 2} {
		got, err := At[int32](b, row, 1)
		if err != nil || got != 9 {
			t.Fatalf("row %d got (%d,%v)", row, got, err)
		}
	}
}

// TestT4_1ViewIndependentHandle memastikan view punya handle sendiri.
func TestT4_1ViewIndependentHandle(t *testing.T) {
	src, err := From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	view, err := src.Transpose()
	if err != nil {
		_ = src.Close()
		t.Fatal(err)
	}
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	if !view.Valid() {
		t.Fatal("view should remain valid after source close")
	}
	got, err := Read[float32](view)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 3, 2, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}
	if err := view.Close(); err != nil {
		t.Fatal(err)
	}
}

// TestT4_1CheckedArithmeticOverflow memverifikasi deteksi overflow kritis.
func TestT4_1CheckedArithmeticOverflow(t *testing.T) {
	if _, err := shape.New(math.MaxInt64, 2); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("shape overflow err=%v", err)
	}
	sh, err := shape.New(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	_, err = NewStridedMetadata(dtype.Float32, sh, []int64{math.MaxInt64, 1})
	if !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("stride overflow err=%v", err)
	}
}

// TestT4_1StringDeterministic memastikan diagnostik aman dan deterministik.
func TestT4_1StringDeterministic(t *testing.T) {
	src, err := From([]int32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	view, err := src.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer view.Close()
	want := "Tensor{dtype=int32, shape=[3 2], strides=[1 3], layout=strided, offset=0, valid=true}"
	if got := view.String(); got != want {
		t.Fatalf("String=%q want=%q", got, want)
	}
	if got := view.String(); got != want {
		t.Fatalf("non-deterministic String=%q", got)
	}
}
