package training

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDefaultPrecisionPolicy(t *testing.T) {
	p := DefaultPrecisionPolicy()
	if p.ParamDtype != dtype.Float32 || p.ComputeDtype != dtype.Float32 {
		t.Fatalf("default should be float32/float32, got %s/%s", p.ParamDtype, p.ComputeDtype)
	}
	if p.LossScale != 1.0 {
		t.Fatalf("default loss scale = %g, want 1", p.LossScale)
	}
	if err := p.Validate(); err != nil {
		t.Fatalf("default policy valid: %v", err)
	}
}

func TestPrecisionPolicyValidate(t *testing.T) {
	cases := []struct {
		name string
		p    PrecisionPolicy
		want error
	}{
		{"valid float16 compute", PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Float16, LossScale: 65504}, nil},
		{"valid bfloat16 param", PrecisionPolicy{ParamDtype: dtype.BFloat16, ComputeDtype: dtype.Float32, LossScale: 1}, nil},
		{"invalid param dtype", PrecisionPolicy{ParamDtype: dtype.Int8, ComputeDtype: dtype.Float32, LossScale: 1}, errs.ErrUnsupportedDType},
		{"invalid compute dtype", PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Int64, LossScale: 1}, errs.ErrUnsupportedDType},
		{"zero loss scale", PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Float32, LossScale: 0}, errs.ErrInvalidArgument},
		{"negative loss scale", PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Float32, LossScale: -1}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.p.Validate()
			if tc.want == nil && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if tc.want != nil && !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestPrecisionPolicyCastParameter(t *testing.T) {
	p := PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Float32, LossScale: 1.0}
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	out, err := p.CastParameter(ts)
	if err != nil {
		ts.Close()
		t.Fatalf("CastParameter: %v", err)
	}
	if out != ts {
		t.Fatal("expected same tensor when dtype matches")
	}
	out.Close()
}

func TestPrecisionPolicyCastComputeFloat16(t *testing.T) {
	p := PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.Float16, LossScale: 1.0}
	ts, err := tensor.From[float32]([]float32{1.5, -2.25, 3.75}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := p.CastCompute(ts)
	if err != nil {
		t.Fatalf("CastCompute: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.Float16 {
		t.Fatalf("out dtype = %s, want float16", meta.DType())
	}

	// Round-trip kembali ke float32 dan periksa nilai.
	back, err := castTensor(out, dtype.Float32)
	if err != nil {
		t.Fatalf("cast back: %v", err)
	}
	defer back.Close()
	values, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if len(values) != 3 {
		t.Fatalf("expected 3 values, got %d", len(values))
	}
	for i, v := range []float32{1.5, -2.25, 3.75} {
		if values[i] != v {
			t.Fatalf("values[%d] = %g, want %g", i, values[i], v)
		}
	}
}

func TestPrecisionPolicyCastBFloat16(t *testing.T) {
	p := PrecisionPolicy{ParamDtype: dtype.Float32, ComputeDtype: dtype.BFloat16, LossScale: 1.0}
	ts, err := tensor.From[float32]([]float32{1.5, -2.25, 3.75}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := p.CastCompute(ts)
	if err != nil {
		t.Fatalf("CastCompute: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.BFloat16 {
		t.Fatalf("out dtype = %s, want bfloat16", meta.DType())
	}
}

func TestPrecisionPolicyNilTensor(t *testing.T) {
	p := DefaultPrecisionPolicy()
	if _, err := p.CastParameter(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if _, err := p.CastCompute(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
}
