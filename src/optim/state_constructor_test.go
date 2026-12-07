package optim

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestNewSGDWithStateCopiesVelocities(t *testing.T) {
	parameter := testParam(t, "weight", []float64{1}, 1)
	defer parameter.Parameter.Close()

	velocities := map[string][]float64{"weight": {0.25}}
	optimizer, err := NewSGDWithState(SGDConfig{LearningRate: 0.1, Momentum: 0.9}, velocities)
	if err != nil {
		t.Fatalf("NewSGDWithState: %v", err)
	}
	defer optimizer.Close()

	velocities["weight"][0] = 99
	data, err := optimizer.MarshalState([]Param{parameter})
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	decoded, err := decodeState(data)
	if err != nil {
		t.Fatalf("decodeState: %v", err)
	}
	assertClose(t, "velocity tersalin", decoded["weight"].vectors[0], []float64{0.25}, 0)

	if _, err := NewSGDWithState(SGDConfig{LearningRate: 0.1}, map[string][]float64{"weight": {math.NaN()}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite velocity error = %v, want ErrInvalidArgument", err)
	}
}

func TestNewAdamWithStateCopiesMomentsAndRejectsBadSnapshot(t *testing.T) {
	parameter := testParam(t, "weight", []float64{1}, 1)
	defer parameter.Parameter.Close()

	first := []float64{0.1}
	second := []float64{0.01}
	optimizer, err := NewAdamWithState(
		AdamConfig{LearningRate: 0.1},
		AdamStateSnapshot{
			Steps:         map[string]int64{"weight": 4},
			FirstMoments:  map[string][]float64{"weight": first},
			SecondMoments: map[string][]float64{"weight": second},
		},
	)
	if err != nil {
		t.Fatalf("NewAdamWithState: %v", err)
	}
	defer optimizer.Close()

	first[0] = 99
	second[0] = 99
	data, err := optimizer.MarshalState([]Param{parameter})
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	decoded, err := decodeState(data)
	if err != nil {
		t.Fatalf("decodeState: %v", err)
	}
	if decoded["weight"].scalars[0] != 4 {
		t.Fatalf("step tersimpan = %v, want 4", decoded["weight"].scalars)
	}
	assertClose(t, "momen pertama tersalin", decoded["weight"].vectors[0], []float64{0.1}, 0)
	assertClose(t, "momen kedua tersalin", decoded["weight"].vectors[1], []float64{0.01}, 0)

	badCases := []AdamStateSnapshot{
		{Steps: map[string]int64{"weight": -1}, FirstMoments: map[string][]float64{"weight": {0}}, SecondMoments: map[string][]float64{"weight": {0}}},
		{Steps: map[string]int64{"weight": 0}, FirstMoments: map[string][]float64{"weight": {0, 0}}, SecondMoments: map[string][]float64{"weight": {0}}},
		{Steps: map[string]int64{"weight": 0}, FirstMoments: map[string][]float64{"weight": {math.Inf(1)}}, SecondMoments: map[string][]float64{"weight": {0}}},
		{Steps: map[string]int64{"weight": 0}, FirstMoments: map[string][]float64{}, SecondMoments: map[string][]float64{"weight": {0}}},
	}
	for _, snapshot := range badCases {
		if _, err := NewAdamWithState(AdamConfig{LearningRate: 0.1}, snapshot); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("bad snapshot %+v error = %v, want ErrInvalidArgument", snapshot, err)
		}
	}
}
