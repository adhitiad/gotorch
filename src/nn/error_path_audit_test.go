package nn

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestNNErrorPathConstructorValidation memastikan konstruktor layer dan loss
// menolak input tidak valid dengan error eksplisit.
func TestNNErrorPathConstructorValidation(t *testing.T) {
	// NewLinear: nama kosong.
	if _, err := NewLinear("", LinearConfig{In: 2, Out: 1, DType: dtype.Float64}); err == nil {
		t.Fatal("NewLinear empty name: expected error")
	}
	// NewLinear: In nol.
	if _, err := NewLinear("l", LinearConfig{In: 0, Out: 1, DType: dtype.Float64}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("NewLinear In=0: %v", err)
	}
	// NewLinear: Out negatif.
	if _, err := NewLinear("l", LinearConfig{In: 2, Out: -1, DType: dtype.Float64}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("NewLinear Out<0: %v", err)
	}
	// NewLinear: dtype non-diferensiasi.
	if _, err := NewLinear("l", LinearConfig{In: 2, Out: 1, DType: dtype.Int32}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("NewLinear Int32: %v", err)
	}
	// NewLinear: RNG nil masih valid (diganti default).
	l, err := NewLinear("l", LinearConfig{In: 2, Out: 1, DType: dtype.Float64})
	if err != nil {
		t.Fatalf("NewLinear valid: %v", err)
	}
	defer l.Close()

	// NewConv2D: InChannels nol.
	if _, err := NewConv2D("c", Conv2DConfig{InChannels: 0, OutChannels: 1, KernelH: 1, KernelW: 1}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("NewConv2D InChannels=0: %v", err)
	}
	// NewConv2D: KernelH nol.
	if _, err := NewConv2D("c", Conv2DConfig{InChannels: 1, OutChannels: 1, KernelH: 0, KernelW: 1}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("NewConv2D KernelH=0: %v", err)
	}
	// NewConv2D: dtype non-diferensiasi.
	if _, err := NewConv2D("c", Conv2DConfig{InChannels: 1, OutChannels: 1, KernelH: 1, KernelW: 1, Stride: 1, DType: dtype.Int32}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("NewConv2D Int32: %v", err)
	}

	// NewDropout: probabilitas di luar [0,1).
	if _, err := NewDropout("d", DropoutConfig{Probability: -0.1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewDropout p=-0.1: %v", err)
	}
	if _, err := NewDropout("d", DropoutConfig{Probability: 1.0}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewDropout p=1.0: %v", err)
	}
	d, err := NewDropout("d", DropoutConfig{Probability: 0.5})
	if err != nil {
		t.Fatalf("NewDropout valid: %v", err)
	}
	defer d.Close()

	// NewLayerNorm: Features nol.
	if _, err := NewLayerNorm("ln", LayerNormConfig{Features: 0}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("NewLayerNorm Features=0: %v", err)
	}
	// NewLayerNorm: dtype non-diferensiasi.
	if _, err := NewLayerNorm("ln", LayerNormConfig{Features: 4, DType: dtype.Int32}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("NewLayerNorm Int32: %v", err)
	}

	// NewMSELoss: reduction tidak dikenal.
	if _, err := NewMSELoss("mse", Reduction("invalid")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewMSELoss invalid reduction: %v", err)
	}
	for _, reduction := range []Reduction{ReductionNone, ReductionMean, ReductionSum} {
		if _, err := NewMSELoss("mse", reduction); err != nil {
			t.Fatalf("NewMSELoss %q: %v", reduction, err)
		}
	}

	// NewModule: nama kosong.
	if _, err := NewModule(""); err == nil {
		t.Fatal("NewModule empty name: expected error")
	}

	// NewParameter: nama kosong.
	ts, _ := tensor.From([]float64{1, 2}, 2)
	defer ts.Close()
	if _, err := NewParameter("", ts, true); err == nil {
		t.Fatal("NewParameter empty name: expected error")
	}
	// NewParameter: value nil.
	if _, err := NewParameter("p", nil, true); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewParameter nil value: %v", err)
	}
	// NewParameter: requiresGrad pada dtype non-diferensiasi.
	intTs, _ := tensor.NewTensor(dtype.Int32, 2)
	defer intTs.Close()
	if _, err := NewParameter("p", intTs, true); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("NewParameter Int32 requiresGrad: %v", err)
	}
}

// TestNNErrorPathForwardValidation memastikan Forward menolak argumen tidak
// valid dan shape/dtype yang tidak cocok dengan error eksplisit.
func TestNNErrorPathForwardValidation(t *testing.T) {
	tape, ctx := newTestContext(t)
	defer tape.Close()

	// Linear Forward: layer nil.
	if _, err := (&Linear{}).Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Linear nil layer: expected error")
	}
	// Linear Forward: ctx nil.
	l, _ := NewLinear("l", LinearConfig{In: 2, Out: 1, DType: dtype.Float64})
	defer l.Close()
	in := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
	if _, err := l.Forward(nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Linear nil ctx: %v", err)
	}
	// Linear Forward: input nil.
	if _, err := l.Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Linear nil input: expected error")
	}
	// Linear Forward: input bukan rank-2.
	bad := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{4}, []float64{1, 2, 3, 4}), true)
	if _, err := l.Forward(ctx, bad); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("Linear rank-1 input: %v", err)
	}
	// Linear Forward: in dimensi tidak cocok.
	bad2 := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6}), true)
	if _, err := l.Forward(ctx, bad2); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("Linear in=3 want 2: %v", err)
	}

	// Conv2D Forward: layer nil / ctx nil.
	c, _ := NewConv2D("c", Conv2DConfig{InChannels: 1, OutChannels: 1, KernelH: 1, KernelW: 1, Stride: 1})
	defer c.Close()
	if _, err := (&Conv2D{}).Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Conv2D nil layer: expected error")
	}
	if _, err := c.Forward(nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Conv2D nil ctx: %v", err)
	}

	// MSELoss Forward: layer nil / ctx nil / prediksi atau target nil.
	mse, _ := NewMSELoss("mse", ReductionMean)
	defer mse.Close()
	if _, err := (&MSELoss{}).Forward(ctx, in, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("MSELoss nil layer: expected error")
	}
	if _, err := mse.Forward(nil, in, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MSELoss nil ctx: %v", err)
	}
	if _, err := mse.Forward(ctx, nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("MSELoss nil prediction: expected error")
	}
	if _, err := mse.Forward(ctx, in, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("MSELoss nil target: expected error")
	}
	// MSELoss Forward: shape tidak cocok.
	pred := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
	tgt := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6}), true)
	if _, err := mse.Forward(ctx, pred, tgt); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("MSELoss shape mismatch: %v", err)
	}

	// CrossEntropyLoss Forward: target bukan Int64.
	ce, _ := NewCrossEntropyLoss("ce")
	defer ce.Close()
	logits := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}), true)
	badTarget := variableOf(t, tape, newTestTensor(t, dtype.Float32, []int64{2}, []float64{0, 1}), true)
	if _, err := (&CrossEntropyLoss{}).Forward(ctx, logits, badTarget); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("CrossEntropy nil layer: expected error")
	}
	if _, err := ce.Forward(nil, logits, badTarget); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("CrossEntropy nil ctx: %v", err)
	}
	if _, err := ce.Forward(ctx, nil, badTarget); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("CrossEntropy nil logits: expected error")
	}
	if _, err := ce.Forward(ctx, logits, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("CrossEntropy nil target: expected error")
	}
	if _, err := ce.Forward(ctx, logits, badTarget); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("CrossEntropy target float: %v", err)
	}

	// Dropout Forward: layer nil / ctx nil / input nil / dtype tidak didukung.
	drop, _ := NewDropout("drop", DropoutConfig{Probability: 0.5})
	defer drop.Close()
	if _, err := (&Dropout{}).Forward(ctx, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Dropout nil layer: expected error")
	}
	if _, err := drop.Forward(nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Dropout nil ctx: %v", err)
	}
	if _, err := drop.Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Dropout nil input: expected error")
	}
	intIn := variableOf(t, tape, newIntTensor(t, []int64{2}, []int64{1, 2}), false)
	if _, err := drop.Forward(ctx, intIn); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Dropout int input: %v", err)
	}

	// LayerNorm Forward: layer nil / ctx nil / input nil.
	ln, _ := NewLayerNorm("ln", LayerNormConfig{Features: 2})
	defer ln.Close()
	if _, err := (&LayerNorm{}).Forward(ctx, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("LayerNorm nil layer: expected error")
	}
	if _, err := ln.Forward(nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("LayerNorm nil ctx: %v", err)
	}
	if _, err := ln.Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("LayerNorm nil input: expected error")
	}

	// Activation Forward: layer nil / ctx nil / input nil.
	act, _ := NewReLU("relu")
	defer act.Close()
	if _, err := (&Activation{}).Forward(ctx, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Activation nil layer: expected error")
	}
	if _, err := act.Forward(nil, in); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Activation nil ctx: %v", err)
	}
	if _, err := act.Forward(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("Activation nil input: expected error")
	}
}
