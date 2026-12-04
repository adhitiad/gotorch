package nn

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestInitErrorPaths(t *testing.T) {
	val, err := tensor.From[float64]([]float64{0, 0, 0, 0}, 2, 2)
	if err != nil {
		t.Fatalf("From: %v", err)
	}
	defer val.Close()

	if err := Fill(nil, func() float64 { return 1 }); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Fill nil tensor: %v", err)
	}
	if err := Fill(val, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Fill nil generator: %v", err)
	}

	intVal, err := tensor.From[int64]([]int64{1, 2}, 2)
	if err != nil {
		t.Fatalf("From int: %v", err)
	}
	defer intVal.Close()
	if err := Fill(intVal, func() float64 { return 1 }); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Fill unsupported dtype: %v", err)
	}

	if err := Uniform(nil, val, 0, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Uniform nil rng: %v", err)
	}
	if err := Uniform(NewRNG(1), val, 1, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Uniform invalid range: %v", err)
	}

	if err := Normal(nil, val, 0, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Normal nil rng: %v", err)
	}
	if err := Normal(NewRNG(1), val, 0, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Normal invalid stddev: %v", err)
	}

	for _, name := range []string{"xu", "xn", "ku", "kn"} {
		name := name
		t.Run(name+"_nil_rng", func(t *testing.T) {
			var err error
			switch name {
			case "xu":
				err = XavierUniform(nil, val)
			case "xn":
				err = XavierNormal(nil, val)
			case "ku":
				err = KaimingUniform(nil, val)
			case "kn":
				err = KaimingNormal(nil, val)
			}
			if !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("%s nil rng: %v", name, err)
			}
		})
	}

	if err := XavierUniform(NewRNG(1), intVal); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("XavierUniform unsupported dtype: %v", err)
	}
}

func TestInitClosedTensor(t *testing.T) {
	val, err := tensor.From[float64]([]float64{1, 2}, 2)
	if err != nil {
		t.Fatalf("From: %v", err)
	}
	if err := val.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := Zeros(val); err == nil {
		t.Fatalf("expected error on closed tensor")
	}
}
