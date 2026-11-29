package training

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestLossMetric menguji agregasi metrik loss.
func TestLossMetric(t *testing.T) {
	m := NewLossMetric()
	if m.Name() != "loss" {
		t.Fatalf("Name = %q, want loss", m.Name())
	}
	if v := m.Value(); v != 0 {
		t.Fatalf("initial Value = %g, want 0", v)
	}

	m.Update(2.0, 2)
	m.Update(4.0, 2)
	if v := m.Value(); v != 3.0 {
		t.Fatalf("Value = %g, want 3.0", v)
	}

	m.Reset()
	if v := m.Value(); v != 0 {
		t.Fatalf("after reset Value = %g, want 0", v)
	}
}

// TestMetricSet menguji agregasi beberapa metrik.
func TestMetricSet(t *testing.T) {
	loss := NewLossMetric()
	set := NewMetricSet(loss)
	set.Add(NewGradientNormMetric())

	set.Update("loss", 5.0, 1)
	set.Update("loss", 7.0, 1)

	if v := set.Value("loss"); v != 6.0 {
		t.Fatalf("loss Value = %g, want 6.0", v)
	}
	if set.Len() != 2 {
		t.Fatalf("Len = %d, want 2", set.Len())
	}

	values := set.Values()
	if len(values) != 2 {
		t.Fatalf("Values length = %d, want 2", len(values))
	}
	if values["loss"] != 6.0 {
		t.Fatalf("values[loss] = %g, want 6.0", values["loss"])
	}

	set.Reset()
	if v := set.Value("loss"); v != 0 {
		t.Fatalf("after reset loss = %g, want 0", v)
	}
}

// TestGradientClipperNoClipping menguji clipper ketika norma di bawah ambang.
func TestGradientClipperNoClipping(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)

	// Buat parameter dan variabel, lalu atur gradien kecil.
	val, err := tensor.From[float64]([]float64{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()

	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}
	grad, err := tensor.From[float64]([]float64{0.1, 0.1, 0.1, 0.1}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	if err := variable.SetGrad(grad); err != nil {
		t.Fatalf("SetGrad: %v", err)
	}

	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipper(10.0)
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	if scale != 1.0 {
		t.Fatalf("scale = %g, want 1.0 (no clipping)", scale)
	}
	if norm < 0 {
		t.Fatalf("norm = %g, should be non-negative", norm)
	}
}

// TestGradientClipperClipping menguji clipper ketika norma melebihi ambang.
func TestGradientClipperClipping(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)

	// Parameter dengan gradien [3, 4], norma = 5.
	val, err := tensor.From[float64]([]float64{1, 0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()

	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}
	grad, err := tensor.From[float64]([]float64{3.0, 4.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	if err := variable.SetGrad(grad); err != nil {
		t.Fatalf("SetGrad: %v", err)
	}

	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipper(1.0)
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	if norm != 5.0 {
		t.Fatalf("norm = %g, want 5.0", norm)
	}
	if scale != 0.2 {
		t.Fatalf("scale = %g, want 0.2", scale)
	}

	// Verifikasi gradien telah diskalakan menjadi [0.6, 0.8].
	variable2, _ := ctx.Variable(param)
	grad2, _ := variable2.Grad()
	defer grad2.Close()
	values, _ := readFloatValues(grad2)
	if len(values) != 2 {
		t.Fatalf("expected 2 values, got %d", len(values))
	}
	if math.Abs(values[0]-0.6) > 1e-6 {
		t.Fatalf("values[0] = %g, want 0.6", values[0])
	}
	if math.Abs(values[1]-0.8) > 1e-6 {
		t.Fatalf("values[1] = %g, want 0.8", values[1])
	}
}

// TestGradientClipperNoGrad menguji clipper dengan parameter yang tidak punya gradien.
func TestGradientClipperNoGrad(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)

	val, err := tensor.From[float64]([]float64{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()

	// Tidak ada SetGrad, sehingga variabel tidak punya gradien.
	_, err = ctx.Variable(param)
	if err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}

	params := []optim.Param{{Name: "w", Parameter: param}}
	clipper := NewGradientClipper(1.0)
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	if norm != 0 {
		t.Fatalf("norm = %g, want 0", norm)
	}
	if scale != 1 {
		t.Fatalf("scale = %g, want 1", scale)
	}
}

// TestOptimizerTrainerValidation menguji validasi konstruktor.
func TestOptimizerTrainerValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	// Nil optimizer.
	if _, err := NewOptimizerTrainer(3, 1, nil, nil, 0, nil, nil, nil, tape); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil optimizer: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	params := []optim.Param{{Name: "w", Parameter: &nn.Parameter{}}}

	// Nil parameters slice (kosong).
	if _, err := NewOptimizerTrainer(3, 1, opt, []optim.Param{}, 0, nil, nil, nil, tape); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty parameters: %v", err)
	}

	// Zero epochs.
	if _, err := NewOptimizerTrainer(0, 1, opt, params, 0, nil, nil, nil, tape); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero epochs: %v", err)
	}

	// Zero numBatches.
	if _, err := NewOptimizerTrainer(3, 0, opt, params, 0, nil, nil, nil, tape); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero numBatches: %v", err)
	}

	// Nil step.
	if _, err := NewOptimizerTrainer(3, 1, opt, params, 0, nil, nil, nil, tape); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil step: %v", err)
	}

	// Nil tape.
	if _, err := NewOptimizerTrainer(3, 1, opt, params, 0, nil, nil, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil tape: %v", err)
	}
}

// TestDtypeImport memastikan paket dtype dapat diimpor.
func TestDtypeImport(t *testing.T) {
	if dtype.Float32.String() != "float32" {
		t.Fatalf("Float32.String = %q, want float32", dtype.Float32.String())
	}
}

// TestSGDConfig memastikan optim.SGD dapat dibuat.
func TestSGDConfig(t *testing.T) {
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	if opt.LearningRate() != 0.01 {
		t.Fatalf("LearningRate = %g, want 0.01", opt.LearningRate())
	}
}

// TestGradientNormMetric menguji metrik norma gradien.
func TestGradientNormMetric(t *testing.T) {
	m := NewGradientNormMetric()
	if m.Name() != "grad_norm" {
		t.Fatalf("Name = %q, want grad_norm", m.Name())
	}
	if v := m.Value(); v != 0 {
		t.Fatalf("initial Value = %g, want 0", v)
	}

	m.SetValue(2.5)
	if v := m.Value(); v != 2.5 {
		t.Fatalf("Value = %g, want 2.5", v)
	}

	m.Reset()
	if v := m.Value(); v != 0 {
		t.Fatalf("after reset Value = %g, want 0", v)
	}
}

// TestContextNil memastikan konteks nol ditangani dengan benar.
func TestContextNil(t *testing.T) {
	var ctx *nn.Context
	if _, err := ctx.Variable(&nn.Parameter{}); err == nil {
		t.Fatal("nil context should be rejected")
	}
}
