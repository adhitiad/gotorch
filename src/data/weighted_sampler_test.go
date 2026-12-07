package data

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func weightedOrder(t *testing.T, sampler Sampler) []int64 {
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

func TestWeightedReplacementSamplerDeterministic(t *testing.T) {
	weights := []float64{0, 1, 3, 0, 2}
	first, err := NewWeightedReplacementSampler(weights, 64, 7)
	if err != nil {
		t.Fatalf("NewWeightedReplacementSampler: %v", err)
	}
	second, err := NewWeightedReplacementSampler(weights, 64, 7)
	if err != nil {
		t.Fatalf("NewWeightedReplacementSampler kedua: %v", err)
	}
	firstOrder := weightedOrder(t, first)
	secondOrder := weightedOrder(t, second)
	for i := range firstOrder {
		if firstOrder[i] != secondOrder[i] {
			t.Fatalf("urutan tidak deterministik pada posisi %d: %v vs %v", i, firstOrder, secondOrder)
		}
		if firstOrder[i] == 0 || firstOrder[i] == 3 {
			t.Fatalf("item berbobot nol terpilih pada posisi %d: %v", i, firstOrder)
		}
	}
	if !first.Replacement() {
		t.Fatal("Replacement() harus true untuk sampler replacement")
	}
	if first.Len() != 64 {
		t.Fatalf("Len = %d, want 64 draws", first.Len())
	}
	counts := map[int64]int{}
	for _, index := range firstOrder {
		counts[index]++
	}
	// Bobot 3 (item 2) harus muncul lebih sering daripada bobot 1 (item 1)
	// secara statistik agregat untuk seed tetap ini.
	if counts[2] <= counts[1] {
		t.Fatalf("distribusi bobot tidak tercermin: counts=%v (order=%v)", counts, firstOrder)
	}
}

func TestWeightedPermutationSampler(t *testing.T) {
	weights := []float64{0, 1, 3, 0, 2}
	sampler, err := NewWeightedPermutationSampler(weights, 7)
	if err != nil {
		t.Fatalf("NewWeightedPermutationSampler: %v", err)
	}
	if sampler.Replacement() {
		t.Fatal("Replacement() harus false untuk permutasi")
	}
	if sampler.Len() != 5 {
		t.Fatalf("Len = %d, want 5 (semua item)", sampler.Len())
	}
	order := weightedOrder(t, sampler)
	seen := map[int64]bool{}
	for _, index := range order {
		if seen[index] {
			t.Fatalf("permutasi duplikat: %v", order)
		}
		seen[index] = true
	}
	if len(seen) != 5 {
		t.Fatalf("permutasi tidak lengkap: %v", order)
	}
	// Item berbobot nol (0 dan 3) harus berada setelah semua item berbobot positif.
	lastPositive := -1
	for position, index := range order {
		if weights[index] > 0 {
			lastPositive = position
		}
	}
	for position, index := range order {
		if weights[index] == 0 && position < lastPositive {
			t.Fatalf("item berbobot nol %d muncul sebelum item positif pada %v", index, order)
		}
	}

	again, err := NewWeightedPermutationSampler(weights, 7)
	if err != nil {
		t.Fatalf("NewWeightedPermutationSampler ulang: %v", err)
	}
	againOrder := weightedOrder(t, again)
	for i := range order {
		if againOrder[i] != order[i] {
			t.Fatalf("permutasi tidak deterministik: %v vs %v", againOrder, order)
		}
	}
}

func TestWeightedSamplerValidation(t *testing.T) {
	cases := []struct {
		name    string
		weights []float64
	}{
		{name: "kosong", weights: nil},
		{name: "negatif", weights: []float64{1, -1}},
		{name: "semua nol", weights: []float64{0, 0}},
		{name: "nan", weights: []float64{1, math.NaN()}},
		{name: "tak hingga", weights: []float64{math.Inf(1)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewWeightedPermutationSampler(tc.weights, 1); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("permutasi = %v, want ErrInvalidArgument", err)
			}
			if _, err := NewWeightedReplacementSampler(tc.weights, 4, 1); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("replacement = %v, want ErrInvalidArgument", err)
			}
		})
	}
	if _, err := NewWeightedReplacementSampler([]float64{1}, 0, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("numSamples 0 = %v, want ErrInvalidArgument", err)
	}
}

func TestWeightedSamplerStateAndEpoch(t *testing.T) {
	weights := []float64{1, 2, 3, 4}
	original, err := NewWeightedReplacementSampler(weights, 16, 11)
	if err != nil {
		t.Fatalf("NewWeightedReplacementSampler: %v", err)
	}
	if err := original.SetEpoch(2); err != nil {
		t.Fatalf("SetEpoch: %v", err)
	}
	if original.Epoch() != 2 {
		t.Fatalf("Epoch = %d, want 2", original.Epoch())
	}
	state, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	restored, err := NewWeightedReplacementSampler(weights, 16, 999)
	if err != nil {
		t.Fatalf("NewWeightedReplacementSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(state); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}
	if restored.Epoch() != 2 || restored.Seed() != 11 {
		t.Fatalf("state restored epoch/seed = %d/%d, want 2/11", restored.Epoch(), restored.Seed())
	}
	wantOrder := weightedOrder(t, original)
	gotOrder := weightedOrder(t, restored)
	for i := range wantOrder {
		if gotOrder[i] != wantOrder[i] {
			t.Fatalf("urutan restored = %v, want %v", gotOrder, wantOrder)
		}
	}

	// Bobot berbeda harus ditolak tanpa mengubah penerima.
	other, err := NewWeightedReplacementSampler([]float64{9, 2, 3, 4}, 16, 5)
	if err != nil {
		t.Fatalf("NewWeightedReplacementSampler other: %v", err)
	}
	if err := other.UnmarshalState(state); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("restore bobot beda = %v, want ErrInvalidState", err)
	}
	if other.Seed() != 5 {
		t.Fatalf("seed penerima berubah setelah restore gagal: %d", other.Seed())
	}
	// Korup ditolak.
	corrupt := append([]byte(nil), state...)
	corrupt[0] = 'X'
	if err := restored.UnmarshalState(corrupt); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("magic korup = %v, want ErrInvalidSerialization", err)
	}
	// Mode berbeda ditolak.
	permutation, err := NewWeightedPermutationSampler(weights, 11)
	if err != nil {
		t.Fatalf("NewWeightedPermutationSampler: %v", err)
	}
	if err := permutation.UnmarshalState(state); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("restore lintas mode = %v, want ErrInvalidState", err)
	}
}
