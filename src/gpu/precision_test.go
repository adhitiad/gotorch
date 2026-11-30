package gpu_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

func TestPrecisionPolicyWithoutSupportedDtypesRejectsCompute(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	decision, err := policy.Resolve(dtype.Float32, false)
	if err == nil {
		t.Fatal("expected unsupported compute dtype error")
	}
	if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("precision error = %v", err)
	}
	if decision.Supported {
		t.Fatal("unsupported decision must not claim support")
	}
}

func TestPrecisionPolicyDeclaresSupportedComputeDtypeWithTolerance(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	if err := policy.AllowMixedPrecision(false); err != nil {
		t.Fatal(err)
	}
	spec := gpu.PrecisionSpec{
		ComputeDType: dtype.Float32,
		MasterDType:  dtype.Float32,
		Tolerance:    accelerator.Tolerance{Absolute: 0, Relative: 0, ULPs: 0},
	}
	if err := policy.Declare(spec); err != nil {
		t.Fatal(err)
	}

	decision, err := policy.Resolve(dtype.Float32, false)
	if err != nil {
		t.Fatal(err)
	}
	if !decision.Supported {
		t.Fatal("declared compute dtype must resolve as supported")
	}
	if decision.ComputeDType != dtype.Float32 || decision.MasterWeightsDType != dtype.Float32 {
		t.Fatalf("decision = %+v", decision)
	}
	if !decision.Tolerance.Exact() {
		t.Fatalf("float32 tolerance = %+v", decision.Tolerance)
	}

	supported := policy.SupportedComputeDTypes()
	if len(supported) != 1 || supported[0] != dtype.Float32 {
		t.Fatalf("supported dtypes = %v", supported)
	}
}

func TestPrecisionPolicyMixedPrecisionUsesMasterWeights(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	if err := policy.AllowMixedPrecision(true); err != nil {
		t.Fatal(err)
	}
	if err := policy.Declare(gpu.PrecisionSpec{
		ComputeDType: dtype.BFloat16,
		MasterDType:  dtype.Float32,
		Tolerance:    accelerator.Tolerance{Absolute: 1e-2, Relative: 0, ULPs: 0},
	}); err != nil {
		t.Fatal(err)
	}

	decision, err := policy.Resolve(dtype.BFloat16, true)
	if err != nil {
		t.Fatal(err)
	}
	if !decision.Supported || !decision.MixedPrecision {
		t.Fatalf("mixed precision decision = %+v err = %v", decision, err)
	}
	if decision.MasterWeightsDType != dtype.Float32 {
		t.Fatalf("mixed precision master weights = %s", decision.MasterWeightsDType)
	}
	if decision.Tolerance.Absolute != 1e-2 {
		t.Fatalf("mixed precision tolerance = %+v", decision.Tolerance)
	}
}

func TestPrecisionPolicyRejectsInvalidMixedPrecisionMasterWeights(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	if err := policy.AllowMixedPrecision(true); err != nil {
		t.Fatal(err)
	}
	if err := policy.Declare(gpu.PrecisionSpec{
		ComputeDType: dtype.Float32,
		MasterDType:  dtype.Float32,
		Tolerance:    accelerator.Tolerance{Absolute: 0, Relative: 0, ULPs: 0},
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mixed precision master weights error = %v", err)
	}
}

func TestPrecisionPolicyRejectsMixedPrecisionWhenDisabled(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	if err := policy.AllowMixedPrecision(false); err != nil {
		t.Fatal(err)
	}
	if err := policy.Declare(gpu.PrecisionSpec{
		ComputeDType: dtype.Float32,
		MasterDType:  dtype.Float32,
		Tolerance:    accelerator.Tolerance{Absolute: 0, Relative: 0, ULPs: 0},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := policy.Resolve(dtype.Float32, true); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mixed precision when disabled error = %v", err)
	}
}

func TestPrecisionPolicyRejectsInvalidTolerance(t *testing.T) {
	policy := gpu.NewPrecisionPolicy()
	if err := policy.Declare(gpu.PrecisionSpec{
		ComputeDType: dtype.Float32,
		MasterDType:  dtype.Float32,
		Tolerance:    accelerator.Tolerance{Absolute: -1, Relative: 0, ULPs: 0},
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid tolerance error = %v", err)
	}
}
