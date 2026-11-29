package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestSchemeString(t *testing.T) {
	cases := []struct {
		s    Scheme
		want string
	}{
		{SchemeNone, "none"},
		{SchemePerTensor, "per_tensor"},
		{SchemePerChannel, "per_channel"},
		{SchemePerBlock, "per_block"},
		{Scheme(99), "scheme(99)"},
	}
	for _, tc := range cases {
		if got := tc.s.String(); got != tc.want {
			t.Fatalf("Scheme(%d).String = %q, want %q", tc.s, got, tc.want)
		}
	}
}

func TestSchemeValid(t *testing.T) {
	if !SchemePerTensor.Valid() || !SchemePerChannel.Valid() || !SchemePerBlock.Valid() || !SchemeNone.Valid() {
		t.Fatal("standard schemes should be valid")
	}
	if Scheme(99).Valid() {
		t.Fatal("scheme 99 should not be valid")
	}
}

func TestRoundingPolicyString(t *testing.T) {
	cases := []struct {
		r    RoundingPolicy
		want string
	}{
		{RoundingNearest, "nearest"},
		{RoundingStochastic, "stochastic"},
		{RoundingFloor, "floor"},
		{RoundingCeil, "ceil"},
		{RoundingPolicy(99), "rounding(99)"},
	}
	for _, tc := range cases {
		if got := tc.r.String(); got != tc.want {
			t.Fatalf("RoundingPolicy(%d).String = %q, want %q", tc.r, got, tc.want)
		}
	}
}

func TestScaleZeroPointValid(t *testing.T) {
	var err error
	err = ScaleZeroPoint{Scale: 1.0, ZeroPoint: 0}.Valid()
	if err != nil {
		t.Fatalf("valid scale/zero point: %v", err)
	}
	err = ScaleZeroPoint{Scale: 0, ZeroPoint: 0}.Valid()
	if err == nil {
		t.Fatal("zero scale should be invalid")
	}
	err = ScaleZeroPoint{Scale: -0.5, ZeroPoint: 0}.Valid()
	if err == nil {
		t.Fatal("negative scale should be invalid")
	} else if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestQuantParamsValidate(t *testing.T) {
	validCases := []QuantParams{
		{Scheme: SchemeNone},
		{Scheme: SchemePerTensor, Scales: []float64{0.5}, ZeroPoints: []int64{0}},
		{Scheme: SchemePerChannel, Scales: []float64{0.5, 1.0}, ZeroPoints: []int64{0, 1}, Axis: 1},
		{Scheme: SchemePerBlock, Scales: []float64{0.5, 1.0}, ZeroPoints: []int64{0, 1}, BlockSize: 16},
	}
	for i, p := range validCases {
		if err := p.Validate(); err != nil {
			t.Fatalf("case %d should be valid: %v", i, err)
		}
	}

	invalidCases := []struct {
		name string
		p    QuantParams
	}{
		{"invalid scheme", QuantParams{Scheme: Scheme(99)}},
		{"invalid rounding", QuantParams{Scheme: SchemeNone, Rounding: RoundingPolicy(99)}},
		{"per_tensor no scales", QuantParams{Scheme: SchemePerTensor}},
		{"per_tensor two scales", QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.5, 1.0}, ZeroPoints: []int64{0, 0}}},
		{"per_tensor zero scale", QuantParams{Scheme: SchemePerTensor, Scales: []float64{0}, ZeroPoints: []int64{0}}},
		{"per_channel empty", QuantParams{Scheme: SchemePerChannel}},
		{"per_channel mismatch", QuantParams{Scheme: SchemePerChannel, Scales: []float64{0.5}, ZeroPoints: []int64{0, 0}}},
		{"per_channel negative axis", QuantParams{Scheme: SchemePerChannel, Scales: []float64{0.5}, ZeroPoints: []int64{0}, Axis: -1}},
		{"per_block zero block size", QuantParams{Scheme: SchemePerBlock, Scales: []float64{0.5}, ZeroPoints: []int64{0}, BlockSize: 0}},
		{"none with scales", QuantParams{Scheme: SchemeNone, Scales: []float64{0.5}, ZeroPoints: []int64{0}}},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.p.Validate()
			if err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
			if !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("expected ErrInvalidArgument for %s, got %v", tc.name, err)
			}
		})
	}
}

func TestQuantParamsGroupCount(t *testing.T) {
	cases := []struct {
		p           QuantParams
		numElements int64
		want        int64
	}{
		{QuantParams{Scheme: SchemeNone}, 100, 0},
		{QuantParams{Scheme: SchemePerTensor}, 100, 1},
		{QuantParams{Scheme: SchemePerChannel, Scales: []float64{1, 2, 3}}, 100, 3},
		{QuantParams{Scheme: SchemePerBlock, BlockSize: 16}, 100, 7}, // ceil(100/16) = 7
		{QuantParams{Scheme: SchemePerBlock, BlockSize: 16}, 32, 2},
		{QuantParams{Scheme: SchemePerBlock, BlockSize: 100}, 100, 1},
	}
	for _, tc := range cases {
		if got := tc.p.GroupCount(tc.numElements); got != tc.want {
			t.Fatalf("GroupCount(%d elements) = %d, want %d (scheme=%s)", tc.numElements, got, tc.want, tc.p.Scheme)
		}
	}
}
