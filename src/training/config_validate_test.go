package training

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestGradientClipConfigValidate(t *testing.T) {
	cases := []struct {
		name    string
		config  GradientClipConfig
		wantErr bool
	}{
		{name: "zero value", config: GradientClipConfig{}},
		{name: "positive bounds", config: GradientClipConfig{MaxNorm: 1.5, MaxValue: 0.5}},
		{name: "negative disables", config: GradientClipConfig{MaxNorm: -1, MaxValue: -2}},
		{name: "nan norm", config: GradientClipConfig{MaxNorm: math.NaN()}, wantErr: true},
		{name: "inf value", config: GradientClipConfig{MaxValue: math.Inf(-1)}, wantErr: true},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			err := testCase.config.Validate()
			if testCase.wantErr {
				if !errors.Is(err, errs.ErrInvalidArgument) {
					t.Fatalf("Validate() = %v, want ErrInvalidArgument", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
		})
	}
}
