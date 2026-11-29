package quantization

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCalibrationMethodString(t *testing.T) {
	cases := []struct {
		c    CalibrationMethod
		want string
	}{
		{CalibrationMinMax, "min_max"},
		{CalibrationMovingAverage, "moving_average"},
		{CalibrationPercentile, "percentile"},
		{CalibrationMethod(99), "calibration(99)"},
	}
	for _, tc := range cases {
		if got := tc.c.String(); got != tc.want {
			t.Fatalf("CalibrationMethod(%d).String = %q, want %q", tc.c, got, tc.want)
		}
	}
}

func TestCalibrationMethodValid(t *testing.T) {
	if !CalibrationMinMax.Valid() || !CalibrationMovingAverage.Valid() || !CalibrationPercentile.Valid() {
		t.Fatal("standard methods should be valid")
	}
	if CalibrationMethod(99).Valid() {
		t.Fatal("method 99 should not be valid")
	}
}

func TestCalibrationStatsUpdate(t *testing.T) {
	var s CalibrationStats
	s.Update(1)
	s.Update(2)
	s.Update(3)
	if s.Count != 3 {
		t.Fatalf("Count = %d, want 3", s.Count)
	}
	if s.Min != 1 {
		t.Fatalf("Min = %g, want 1", s.Min)
	}
	if s.Max != 3 {
		t.Fatalf("Max = %g, want 3", s.Max)
	}
	if s.AbsMax != 3 {
		t.Fatalf("AbsMax = %g, want 3", s.AbsMax)
	}
	if s.Sum != 6 {
		t.Fatalf("Sum = %g, want 6", s.Sum)
	}
	if s.Mean != 2 {
		t.Fatalf("Mean = %g, want 2", s.Mean)
	}
}

func TestCalibrationStatsNegativeValues(t *testing.T) {
	var s CalibrationStats
	s.Update(-5)
	s.Update(2)
	s.Update(-8)
	if s.Min != -8 {
		t.Fatalf("Min = %g, want -8", s.Min)
	}
	if s.Max != 2 {
		t.Fatalf("Max = %g, want 2", s.Max)
	}
	if s.AbsMax != 8 {
		t.Fatalf("AbsMax = %g, want 8", s.AbsMax)
	}
	if s.Mean != -11.0/3.0 {
		t.Fatalf("Mean = %g, want -3.666...", s.Mean)
	}
}

func TestCalibrationStatsMerge(t *testing.T) {
	var a, b CalibrationStats
	a.Update(1)
	a.Update(2)
	b.Update(3)
	b.Update(4)
	a.Merge(&b)
	if a.Count != 4 {
		t.Fatalf("Count = %d, want 4", a.Count)
	}
	if a.Min != 1 {
		t.Fatalf("Min = %g, want 1", a.Min)
	}
	if a.Max != 4 {
		t.Fatalf("Max = %g, want 4", a.Max)
	}
	if a.AbsMax != 4 {
		t.Fatalf("AbsMax = %g, want 4", a.AbsMax)
	}
}

func TestCalibrationStatsPercentile(t *testing.T) {
	var s CalibrationStats
	for i := 1; i <= 10; i++ {
		s.Update(float64(i))
	}
	if got := s.Percentile(50); got != 5.5 {
		t.Fatalf("50th percentile = %g, want 5.5", got)
	}
	if got := s.Percentile(0); got != 1 {
		t.Fatalf("0th percentile = %g, want 1", got)
	}
	if got := s.Percentile(100); got != 10 {
		t.Fatalf("100th percentile = %g, want 10", got)
	}
}

func TestCalibrationStatsStdDev(t *testing.T) {
	var s CalibrationStats
	s.Update(2)
	s.Update(4)
	s.Update(4)
	s.Update(4)
	s.Update(5)
	s.Update(5)
	s.Update(7)
	s.Update(9)
	// stddev of [2,4,4,4,5,5,7,9] = 2.0
	if got := s.StdDev(); math_abs(got-2.0) > 1e-9 {
		t.Fatalf("StdDev = %g, want 2.0", got)
	}
}

func math_abs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

func TestNewCalibrationObserver(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}
	if o.Name != "obs1" {
		t.Fatalf("Name = %q, want obs1", o.Name)
	}
	if o.Method != CalibrationMinMax {
		t.Fatalf("Method = %v, want min_max", o.Method)
	}
	if o.Momentum != 0.9 {
		t.Fatalf("Momentum = %g, want 0.9", o.Momentum)
	}

	// Nil name.
	if _, err := NewCalibrationObserver("", CalibrationMinMax); err == nil {
		t.Fatal("expected error for empty name")
	}
	// Invalid method.
	if _, err := NewCalibrationObserver("obs2", CalibrationMethod(99)); err == nil {
		t.Fatal("expected error for invalid method")
	}
}

func TestCalibrationObserverObserve(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}

	ts, err := tensor.From[float32]([]float32{1, -2, 3, -4, 5}, 5)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	stats := o.Stats()
	if stats.Count != 5 {
		t.Fatalf("Count = %d, want 5", stats.Count)
	}
	if stats.AbsMax != 5 {
		t.Fatalf("AbsMax = %g, want 5", stats.AbsMax)
	}
}

func TestCalibrationObserverScaleZeroPoint(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}

	// No samples yet.
	if _, _, err := o.ScaleZeroPoint(); err == nil {
		t.Fatal("expected error for uninitialized observer")
	}

	ts, err := tensor.From[float32]([]float32{1, -2, 3, -4, 5}, 5)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	scale, zp, err := o.ScaleZeroPoint()
	if err != nil {
		t.Fatalf("ScaleZeroPoint: %v", err)
	}
	wantScale := 5.0 / 127.0
	if scale != wantScale {
		t.Fatalf("scale = %g, want %g", scale, wantScale)
	}
	if zp != 0 {
		t.Fatalf("zero point = %d, want 0", zp)
	}
}

func TestCalibrationObserverPercentile(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationPercentile)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}

	ts, err := tensor.From[float32]([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 10)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	scale, _, err := o.ScaleZeroPoint()
	if err != nil {
		t.Fatalf("ScaleZeroPoint: %v", err)
	}
	// 99.9 percentile of [1..10] abs values = 9.991.
	wantScale := 9.991 / 127.0
	if math_abs(scale-wantScale) > 1e-6 {
		t.Fatalf("scale = %g, want ~%g", scale, wantScale)
	}
}

func TestCalibrationObserverMovingAverage(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMovingAverage)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}

	ts, err := tensor.From[float32]([]float32{10}, 1)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	scale, _, err := o.ScaleZeroPoint()
	if err != nil {
		t.Fatalf("ScaleZeroPoint: %v", err)
	}
	wantScale := 10.0 / 127.0
	if scale != wantScale {
		t.Fatalf("scale = %g, want %g", scale, wantScale)
	}
}

func TestCalibrationObserverCalibrateLayer(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}

	ts, err := tensor.From[float32]([]float32{1, -2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	params, err := o.CalibrateLayer(0)
	if err != nil {
		t.Fatalf("CalibrateLayer: %v", err)
	}
	if params.Scheme != SchemePerTensor {
		t.Fatalf("Scheme = %v, want per_tensor", params.Scheme)
	}
	if len(params.Scales) != 1 {
		t.Fatalf("Scales length = %d, want 1", len(params.Scales))
	}
	wantScale := 3.0 / 127.0
	if params.Scales[0] != wantScale {
		t.Fatalf("Scales[0] = %g, want %g", params.Scales[0], wantScale)
	}
	if params.Axis != 0 {
		t.Fatalf("Axis = %d, want 0", params.Axis)
	}
}

func TestCalibrationObserverNilTensor(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}
	var nilTensor *tensor.Tensor
	err = o.Observe(nilTensor)
	if err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestCalibrationObserverUnsupportedDType(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}
	ts, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()
	err = o.Observe(ts)
	if err == nil {
		t.Fatal("expected error for int32 tensor")
	}
	if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
}

func TestCalibrationObserverReset(t *testing.T) {
	o, err := NewCalibrationObserver("obs1", CalibrationMinMax)
	if err != nil {
		t.Fatalf("NewCalibrationObserver: %v", err)
	}
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()
	if err := o.Observe(ts); err != nil {
		t.Fatalf("Observe: %v", err)
	}
	o.Reset()
	stats := o.Stats()
	if stats.Count != 0 {
		t.Fatalf("Count after reset = %d, want 0", stats.Count)
	}
}

func TestCalibrationObserverNil(t *testing.T) {
	var o *CalibrationObserver
	if err := o.Observe(nil); err == nil {
		t.Fatal("expected error for nil observer")
	}
	if _, _, err := o.ScaleZeroPoint(); err == nil {
		t.Fatal("expected error for nil observer")
	}
	if _, err := o.CalibrateLayer(0); err == nil {
		t.Fatal("expected error for nil observer")
	}
}
