package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestOptim8StateFormatString(t *testing.T) {
	cases := []struct {
		f    Optim8StateFormat
		want string
	}{
		{Optim8StateNone, "none"},
		{Optim8StateAbsmax, "absmax"},
		{Optim8StateBlockwise, "blockwise"},
		{Optim8StateFormat(99), "optim8(99)"},
	}
	for _, tc := range cases {
		if got := tc.f.String(); got != tc.want {
			t.Fatalf("Optim8StateFormat(%d).String = %q, want %q", tc.f, got, tc.want)
		}
	}
}

func TestOptim8StateFormatValid(t *testing.T) {
	if !Optim8StateNone.Valid() || !Optim8StateAbsmax.Valid() || !Optim8StateBlockwise.Valid() {
		t.Fatal("standard formats should be valid")
	}
	if Optim8StateFormat(99).Valid() {
		t.Fatal("format 99 should not be valid")
	}
}

func TestOptim8StateAbsmaxRoundTrip(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0}
	state, err := QuantizeState(values, Optim8StateAbsmax, 0)
	if err != nil {
		t.Fatalf("QuantizeState: %v", err)
	}
	if state.Format != Optim8StateAbsmax {
		t.Fatalf("Format = %v, want absmax", state.Format)
	}
	if state.Absmax <= 0 {
		t.Fatalf("Absmax = %g, want positive", state.Absmax)
	}
	if len(state.Values) != len(values) {
		t.Fatalf("Values length = %d, want %d", len(state.Values), len(values))
	}

	back, err := state.Dequantize(int64(len(values)))
	if err != nil {
		t.Fatalf("Dequantize: %v", err)
	}
	// Toleransi: 1 level kuantisasi, terima error hingga 5%.
	for i, v := range values {
		relErr := math_abs(float64(back[i]-v)) / math_abs(float64(v))
		if relErr > 0.05 {
			t.Fatalf("values[%d] = %g, dequantized = %g, relErr = %g", i, v, back[i], relErr)
		}
	}
}

func TestOptim8StateBlockwiseRoundTrip(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0}
	state, err := QuantizeState(values, Optim8StateBlockwise, 4)
	if err != nil {
		t.Fatalf("QuantizeState: %v", err)
	}
	if state.Format != Optim8StateBlockwise {
		t.Fatalf("Format = %v, want blockwise", state.Format)
	}
	if state.BlockSize != 4 {
		t.Fatalf("BlockSize = %d, want 4", state.BlockSize)
	}
	if state.NumBlocks(int64(len(values))) != 3 {
		t.Fatalf("NumBlocks = %d, want 3", state.NumBlocks(int64(len(values))))
	}
	if len(state.BlockAbsmaxes) != 3 {
		t.Fatalf("BlockAbsmaxes length = %d, want 3", len(state.BlockAbsmaxes))
	}

	back, err := state.Dequantize(int64(len(values)))
	if err != nil {
		t.Fatalf("Dequantize: %v", err)
	}
	for i, v := range values {
		relErr := math_abs(float64(back[i]-v)) / math_abs(float64(v))
		if relErr > 0.05 {
			t.Fatalf("values[%d] = %g, dequantized = %g, relErr = %g", i, v, back[i], relErr)
		}
	}
}

func TestOptim8StateValidate(t *testing.T) {
	state := &Optim8State{
		Format: Optim8StateAbsmax,
		Absmax: 1.0,
		Values: []int8{1, 2, 3},
	}
	if err := state.Validate(3); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	// Invalid format.
	state2 := state
	state2.Format = Optim8StateFormat(99)
	err := state2.Validate(3)
	if err == nil {
		t.Fatal("expected error for invalid format")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Wrong values length.
	state3 := state
	state3.Values = []int8{1, 2}
	err = state3.Validate(3)
	if err == nil {
		t.Fatal("expected error for wrong values length")
	}

	// Zero absmax.
	state4 := state
	state4.Absmax = 0
	err = state4.Validate(3)
	if err == nil {
		t.Fatal("expected error for zero absmax")
	}

	// Blockwise with wrong block absmaxes.
	state5 := &Optim8State{
		Format:        Optim8StateBlockwise,
		BlockSize:     2,
		BlockAbsmaxes: []float32{1.0},
		Values:        []int8{1, 2, 3, 4},
	}
	if err := state5.Validate(4); err == nil {
		t.Fatal("expected error for wrong block absmaxes length")
	}

	// Blockwise with zero block absmax.
	state6 := &Optim8State{
		Format:        Optim8StateBlockwise,
		BlockSize:     2,
		BlockAbsmaxes: []float32{1.0, 0.0},
		Values:        []int8{1, 2, 3, 4},
	}
	if err := state6.Validate(4); err == nil {
		t.Fatal("expected error for zero block absmax")
	}
}

func TestOptim8StateNil(t *testing.T) {
	var s *Optim8State
	if _, err := s.Dequantize(3); err == nil {
		t.Fatal("expected error for nil state")
	}
	if err := s.Validate(3); err == nil {
		t.Fatal("expected error for nil state")
	}
}

func TestQuantizeStateErrors(t *testing.T) {
	// Nil values.
	if _, err := QuantizeState(nil, Optim8StateAbsmax, 0); err == nil {
		t.Fatal("expected error for nil values")
	}
	// Invalid format.
	if _, err := QuantizeState([]float32{1, 2, 3}, Optim8StateFormat(99), 0); err == nil {
		t.Fatal("expected error for invalid format")
	}
	// Blockwise with zero block size.
	if _, err := QuantizeState([]float32{1, 2, 3}, Optim8StateBlockwise, 0); err == nil {
		t.Fatal("expected error for zero block size with blockwise")
	}
}

func TestOptim8UpdateRuleString(t *testing.T) {
	cases := []struct {
		r    Optim8UpdateRule
		want string
	}{
		{Optim8UpdateSGD, "sgd"},
		{Optim8UpdateAdam8bit, "adam8bit"},
		{Optim8UpdateRule(99), "optim8update(99)"},
	}
	for _, tc := range cases {
		if got := tc.r.String(); got != tc.want {
			t.Fatalf("Optim8UpdateRule(%d).String = %q, want %q", tc.r, got, tc.want)
		}
	}
}

func TestOptim8UpdateRuleValid(t *testing.T) {
	if !Optim8UpdateSGD.Valid() || !Optim8UpdateAdam8bit.Valid() {
		t.Fatal("standard update rules should be valid")
	}
	if Optim8UpdateRule(99).Valid() {
		t.Fatal("update rule 99 should not be valid")
	}
}

func TestOptim8ConfigValidate(t *testing.T) {
	c := DefaultOptim8Config()
	if err := c.Validate(); err != nil {
		t.Fatalf("default config valid: %v", err)
	}

	// Invalid update rule.
	c2 := c
	c2.UpdateRule = Optim8UpdateRule(99)
	if err := c2.Validate(); err == nil {
		t.Fatal("expected error for invalid update rule")
	}

	// Invalid state format.
	c3 := c
	c3.StateFormat = Optim8StateFormat(99)
	if err := c3.Validate(); err == nil {
		t.Fatal("expected error for invalid state format")
	}

	// Zero learning rate.
	c4 := c
	c4.LearningRate = 0
	if err := c4.Validate(); err == nil {
		t.Fatal("expected error for zero learning rate")
	}

	// Blockwise with zero block size.
	c5 := c
	c5.StateFormat = Optim8StateBlockwise
	c5.BlockSize = 0
	if err := c5.Validate(); err == nil {
		t.Fatal("expected error for zero block size with blockwise")
	}

	// Adam with invalid beta1.
	c6 := c
	c6.UpdateRule = Optim8UpdateAdam8bit
	c6.Beta1 = 1.5
	if err := c6.Validate(); err == nil {
		t.Fatal("expected error for invalid beta1")
	}

	// Adam with invalid beta2.
	c7 := c
	c7.UpdateRule = Optim8UpdateAdam8bit
	c7.Beta2 = 0
	if err := c7.Validate(); err == nil {
		t.Fatal("expected error for invalid beta2")
	}

	// Adam with invalid epsilon.
	c8 := c
	c8.UpdateRule = Optim8UpdateAdam8bit
	c8.Epsilon = -1
	if err := c8.Validate(); err == nil {
		t.Fatal("expected error for invalid epsilon")
	}
}
