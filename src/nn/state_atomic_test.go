package nn

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func readLinearWeight(t *testing.T, lin *Linear) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](lin.Weight.Value())
	if err != nil {
		t.Fatalf("membaca weight: %v", err)
	}
	return values
}

func equalFloats(left, right []float64) bool {
	if len(left) != len(right) {
		return false
	}
	for index := range left {
		if left[index] != right[index] {
			return false
		}
	}
	return true
}

func TestLoadStateDictValidationIsAtomic(t *testing.T) {
	lin, err := NewLinear("lin", LinearConfig{
		In: 2, Out: 2, DType: dtype.Float64, Bias: true,
		RNG: rand.New(rand.NewSource(1)),
	})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer lin.Close()
	before := readLinearWeight(t, lin)

	goodWeight, err := tensor.From[float64]([]float64{9, 9, 9, 9}, 2, 2)
	if err != nil {
		t.Fatalf("tensor weight: %v", err)
	}
	badBias, err := tensor.From[float64]([]float64{1, 2, 3}, 3)
	if err != nil {
		goodWeight.Close()
		t.Fatalf("tensor bias: %v", err)
	}
	state := NewStateDict()
	defer state.Close()
	if err := state.Put("lin.weight", goodWeight); err != nil {
		t.Fatalf("Put weight: %v", err)
	}
	goodWeight.Close()
	if err := state.Put("lin.bias", badBias); err != nil {
		t.Fatalf("Put bias: %v", err)
	}
	badBias.Close()

	if err := LoadStateDict(lin, state); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("LoadStateDict dengan bias berbentuk salah: %v, want ErrInvalidState", err)
	}
	after := readLinearWeight(t, lin)
	if !equalFloats(before, after) {
		t.Fatalf("weight berubah setelah restore gagal: sebelum %v, sesudah %v", before, after)
	}
}

func TestLoadStateDictUnknownEntryIsAtomic(t *testing.T) {
	lin, err := NewLinear("lin", LinearConfig{
		In: 2, Out: 2, DType: dtype.Float64, Bias: true,
		RNG: rand.New(rand.NewSource(1)),
	})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer lin.Close()
	before := readLinearWeight(t, lin)

	goodWeight, err := tensor.From[float64]([]float64{9, 9, 9, 9}, 2, 2)
	if err != nil {
		t.Fatalf("tensor weight: %v", err)
	}
	unknown, err := tensor.From[float64]([]float64{1}, 1)
	if err != nil {
		goodWeight.Close()
		t.Fatalf("tensor unknown: %v", err)
	}
	state := NewStateDict()
	defer state.Close()
	if err := state.Put("lin.weight", goodWeight); err != nil {
		t.Fatalf("Put weight: %v", err)
	}
	goodWeight.Close()
	if err := state.Put("nope", unknown); err != nil {
		t.Fatalf("Put nope: %v", err)
	}
	unknown.Close()

	if err := LoadStateDict(lin, state); err == nil {
		t.Fatal("LoadStateDict dengan entri tak dikenal harus gagal")
	}
	after := readLinearWeight(t, lin)
	if !equalFloats(before, after) {
		t.Fatalf("weight berubah setelah restore gagal: sebelum %v, sesudah %v", before, after)
	}
}

func TestLoadStateDictValidAppliesAll(t *testing.T) {
	lin, err := NewLinear("lin", LinearConfig{
		In: 2, Out: 2, DType: dtype.Float64, Bias: true,
		RNG: rand.New(rand.NewSource(1)),
	})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer lin.Close()

	weight, err := tensor.From[float64]([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor weight: %v", err)
	}
	bias, err := tensor.From[float64]([]float64{5, 6}, 2)
	if err != nil {
		weight.Close()
		t.Fatalf("tensor bias: %v", err)
	}
	state := NewStateDict()
	defer state.Close()
	if err := state.Put("lin.weight", weight); err != nil {
		t.Fatalf("Put weight: %v", err)
	}
	weight.Close()
	if err := state.Put("lin.bias", bias); err != nil {
		t.Fatalf("Put bias: %v", err)
	}
	bias.Close()

	if err := LoadStateDict(lin, state); err != nil {
		t.Fatalf("LoadStateDict valid: %v", err)
	}
	if got := readLinearWeight(t, lin); !equalFloats(got, []float64{1, 2, 3, 4}) {
		t.Fatalf("weight setelah load = %v, want [1 2 3 4]", got)
	}
	biasValues, err := tensor.Read[float64](lin.Bias.Value())
	if err != nil {
		t.Fatalf("membaca bias: %v", err)
	}
	if !equalFloats(biasValues, []float64{5, 6}) {
		t.Fatalf("bias setelah load = %v, want [5 6]", biasValues)
	}
}
