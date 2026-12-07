package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func groupedOrder(t *testing.T, sampler Sampler) []int64 {
	t.Helper()
	out := make([]int64, sampler.Len())
	for position := range out {
		index, err := sampler.Index(context.Background(), int64(position))
		if err != nil {
			t.Fatalf("Index(%d): %v", position, err)
		}
		out[position] = index
	}
	return out
}

func TestLengthGroupedSamplerOrdering(t *testing.T) {
	base, err := NewSequentialSampler(6)
	if err != nil {
		t.Fatalf("NewSequentialSampler: %v", err)
	}
	lengths := []int64{5, 1, 4, 1, 3, 2}
	grouped, err := NewLengthGroupedSampler(base, lengths)
	if err != nil {
		t.Fatalf("NewLengthGroupedSampler: %v", err)
	}
	got := groupedOrder(t, grouped)
	want := []int64{1, 3, 5, 4, 2, 0}
	if len(got) != len(want) {
		t.Fatalf("urutan = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("urutan = %v, want %v (panjang non-decreasing)", got, want)
		}
	}
	// Permutasi lengkap: setiap posisi asal tepat sekali (identitas lestari).
	seen := make(map[int64]bool)
	for _, index := range got {
		if seen[index] {
			t.Fatalf("indeks %d muncul ganda pada %v", index, got)
		}
		seen[index] = true
	}

	if _, err := NewLengthGroupedSampler(nil, lengths); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("base nil = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewLengthGroupedSampler(base, []int64{1, 2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("lengths tidak sejajar = %v, want ErrInvalidArgument", err)
	}
	negative := append([]int64(nil), lengths...)
	negative[2] = -1
	if _, err := NewLengthGroupedSampler(base, negative); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("panjang negatif = %v, want ErrInvalidArgument", err)
	}
	if _, err := grouped.Index(context.Background(), 6); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("Index di luar batas = %v, want ErrOutOfBounds", err)
	}
}

func TestLengthGroupedSamplerStateRoundTrip(t *testing.T) {
	lengths := []int64{3, 1, 2, 1, 3, 2}
	baseOriginal, err := NewRandomSampler(6, 42)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	original, err := NewLengthGroupedSampler(baseOriginal, lengths)
	if err != nil {
		t.Fatalf("NewLengthGroupedSampler: %v", err)
	}
	state, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	wantOrder := groupedOrder(t, original)

	baseRestored, err := NewRandomSampler(6, 999)
	if err != nil {
		t.Fatalf("NewRandomSampler restored: %v", err)
	}
	restored, err := NewLengthGroupedSampler(baseRestored, lengths)
	if err != nil {
		t.Fatalf("NewLengthGroupedSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(state); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}
	gotOrder := groupedOrder(t, restored)
	if len(gotOrder) != len(wantOrder) {
		t.Fatalf("urutan hasil restore = %v, want %v", gotOrder, wantOrder)
	}
	for i := range wantOrder {
		if gotOrder[i] != wantOrder[i] {
			t.Fatalf("urutan hasil restore = %v, want %v", gotOrder, wantOrder)
		}
	}

	if err := restored.UnmarshalState(state[:len(state)-3]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("state terpotong = %v, want ErrInvalidSerialization", err)
	}

	sequential, err := NewSequentialSampler(6)
	if err != nil {
		t.Fatalf("NewSequentialSampler: %v", err)
	}
	groupedSeq, err := NewLengthGroupedSampler(sequential, lengths)
	if err != nil {
		t.Fatalf("NewLengthGroupedSampler sequential: %v", err)
	}
	if _, err := groupedSeq.MarshalState(); err != nil {
		t.Fatalf("MarshalState sequential (stateful): %v", err)
	}

	plain := fixedSampler{indices: []int64{0, 1, 2, 3, 4, 5}}
	groupedPlain, err := NewLengthGroupedSampler(plain, lengths)
	if err != nil {
		t.Fatalf("NewLengthGroupedSampler fixed: %v", err)
	}
	if _, err := groupedPlain.MarshalState(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("MarshalState base non-stateful = %v, want ErrUnsupportedOperation", err)
	}
}
