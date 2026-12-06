package training

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func policyRig(t *testing.T, paramValues []float64) (*autograd.Tape, *nn.Context, *nn.Parameter) {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	value, err := tensor.From[float64](paramValues, int64(len(paramValues)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		value.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	value.Close()
	t.Cleanup(func() { _ = param.Close() })
	return tape, ctx, param
}

func setPolicyGrad(t *testing.T, ctx *nn.Context, param *nn.Parameter, values []float64) {
	t.Helper()
	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("Variable: %v", err)
	}
	grad, err := tensor.From[float64](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor grad: %v", err)
	}
	if err := variable.SetGrad(grad); err != nil {
		grad.Close()
		t.Fatalf("SetGrad: %v", err)
	}
}

func readPolicyGrad(t *testing.T, ctx *nn.Context, param *nn.Parameter) []float64 {
	t.Helper()
	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("Variable: %v", err)
	}
	grad, err := variable.Grad()
	if err != nil {
		t.Fatalf("Grad: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatalf("Read grad: %v", err)
	}
	return values
}

func readPolicyParam(t *testing.T, param *nn.Parameter) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](param.Value())
	if err != nil {
		t.Fatalf("Read param: %v", err)
	}
	return values
}

func assertPolicyValues(t *testing.T, what string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: panjang %d, want %d", what, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("%s[%d] = %g, want %g", what, i, got[i], want[i])
		}
	}
}

func TestGradientClipperValueClipping(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0, 0})
	setPolicyGrad(t, ctx, param, []float64{3, -5, 0.5})
	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipperWithConfig(GradientClipConfig{MaxValue: 2})
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	if scale != 1 {
		t.Fatalf("scale = %g, want 1 untuk clipping nilai murni", scale)
	}
	if math.Abs(norm-math.Sqrt(34.25)) > 1e-12 {
		t.Fatalf("norma = %g, want sqrt(34.25)", norm)
	}
	assertPolicyValues(t, "gradien terklip nilai", readPolicyGrad(t, ctx, param), []float64{2, -2, 0.5})
}

func TestGradientClipperNormThenValue(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0})
	setPolicyGrad(t, ctx, param, []float64{3, 4})
	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipperWithConfig(GradientClipConfig{MaxNorm: 2.5, MaxValue: 1})
	norm, scale, err := clipper.Clip(ctx, params)
	if err != nil {
		t.Fatalf("Clip: %v", err)
	}
	if norm != 5 || scale != 0.5 {
		t.Fatalf("norm/scale = %g/%g, want 5/0.5", norm, scale)
	}
	// Urutan: skala norma dulu ([1.5, 2]), lalu klip nilai ke [-1, 1].
	assertPolicyValues(t, "gradien terklip norma+nilai", readPolicyGrad(t, ctx, param), []float64{1, 1})
}

func TestGradientClipperRejectsNonFinite(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0})
	setPolicyGrad(t, ctx, param, []float64{1, math.NaN()})
	params := []optim.Param{{Name: "w", Parameter: param}}

	clipper := NewGradientClipper(10)
	if _, _, err := clipper.Clip(ctx, params); !errors.Is(err, errs.ErrNonFiniteGradient) {
		t.Fatalf("Clip NaN: %v, want ErrNonFiniteGradient", err)
	}
	got := readPolicyGrad(t, ctx, param)
	if got[0] != 1 || !math.IsNaN(got[1]) {
		t.Fatalf("gradien berubah setelah penolakan non-finite: %v", got)
	}
}

func TestScaleGradientsAndFiniteCheck(t *testing.T) {
	_, ctx, param := policyRig(t, []float64{0, 0})
	setPolicyGrad(t, ctx, param, []float64{1, -2})
	params := []optim.Param{{Name: "w", Parameter: param}}

	if err := ScaleGradients(ctx, params, 3); err != nil {
		t.Fatalf("ScaleGradients: %v", err)
	}
	assertPolicyValues(t, "gradien terskala", readPolicyGrad(t, ctx, param), []float64{3, -6})

	found, err := CheckFiniteGradients(ctx, params)
	if err != nil || found {
		t.Fatalf("CheckFiniteGradients finite = (%v, %v), want (false, nil)", found, err)
	}

	setPolicyGrad(t, ctx, param, []float64{math.Inf(1), 0})
	found, err = CheckFiniteGradients(ctx, params)
	if err != nil || !found {
		t.Fatalf("CheckFiniteGradients inf = (%v, %v), want (true, nil)", found, err)
	}

	if err := ScaleGradients(ctx, params, math.NaN()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("faktor NaN: %v, want ErrInvalidArgument", err)
	}
	if err := ScaleGradients(nil, params, 1); err != nil {
		t.Fatalf("faktor 1 dengan ctx nil harus no-op: %v", err)
	}
}

func TestLossScalerGrowthBackoffFloor(t *testing.T) {
	scaler, err := NewLossScaler(4, 3)
	if err != nil {
		t.Fatalf("NewLossScaler: %v", err)
	}
	if scaler.Scale() != 4 {
		t.Fatalf("skala awal = %g, want 4", scaler.Scale())
	}
	for i := 0; i < 2; i++ {
		if scaler.Update(false) {
			t.Fatal("langkah finite tidak boleh dilewati")
		}
	}
	if scaler.Scale() != 4 {
		t.Fatalf("skala setelah 2 finite = %g, want 4 (belum interval)", scaler.Scale())
	}
	if scaler.Update(false) {
		t.Fatal("langkah finite ketiga tidak boleh dilewati")
	}
	if scaler.Scale() != 8 {
		t.Fatalf("skala setelah interval = %g, want 8", scaler.Scale())
	}
	if !scaler.Update(true) {
		t.Fatal("langkah inf harus dilaporkan untuk dilewati")
	}
	if scaler.Scale() != 4 {
		t.Fatalf("skala setelah inf = %g, want 4 (setengah)", scaler.Scale())
	}

	// Lantai backoff untuk skala awal di bawah 1 adalah skala awal itu.
	small, err := NewLossScaler(0.5, 2)
	if err != nil {
		t.Fatalf("NewLossScaler kecil: %v", err)
	}
	if !small.Update(true) || small.Scale() != 0.5 {
		t.Fatalf("skala kecil setelah inf = %g, want 0.5", small.Scale())
	}
}

func TestLossScalerStateRoundTrip(t *testing.T) {
	scaler, err := NewLossScaler(2, 5)
	if err != nil {
		t.Fatalf("NewLossScaler: %v", err)
	}
	scaler.Update(false)
	scaler.Update(false)
	data, err := scaler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	restored, err := NewLossScaler(99, 7)
	if err != nil {
		t.Fatalf("NewLossScaler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}
	if restored.Scale() != 2 {
		t.Fatalf("skala restored = %g, want 2", restored.Scale())
	}
	// Penghitung ikut berpindah: 3 finite lagi mencapai interval 5.
	restored.Update(false)
	restored.Update(false)
	restored.Update(false)
	if restored.Scale() != 4 {
		t.Fatalf("skala setelah pertumbuhan restored = %g, want 4", restored.Scale())
	}

	corrupt := append([]byte(nil), data...)
	corrupt[0] = 'X'
	if err := restored.UnmarshalState(corrupt); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("state korup: %v, want ErrInvalidSerialization", err)
	}
}

// gradInjectionStep membuat TrainStepFunc yang menyuntikkan gradien
// per-batch (menjumlahkan bila variabel sudah punya gradien dalam grup).
func gradInjectionStep(param *nn.Parameter, gradsByBatch [][]float64) TrainStepFunc {
	return func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		nnCtx := NNContextFromContext(ctx)
		if nnCtx == nil {
			return 0, errors.New("nn context tidak tersedia dari trainer")
		}
		variable, err := nnCtx.Variable(param)
		if err != nil {
			return 0, err
		}
		grads := gradsByBatch[batchIndex]
		current := make([]float64, len(grads))
		if existing, err := variable.Grad(); err == nil {
			values, readErr := tensor.Read[float64](existing)
			_ = existing.Close()
			if readErr != nil {
				return 0, readErr
			}
			copy(current, values)
		}
		for i := range current {
			current[i] += grads[i]
		}
		gradTensor, err := tensor.From[float64](current, int64(len(current)))
		if err != nil {
			return 0, err
		}
		if err := variable.SetGrad(gradTensor); err != nil {
			gradTensor.Close()
			return 0, err
		}
		return 0.5, nil
	}
}

func TestOptimizerTrainerAccumulationMeanGradient(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	step := gradInjectionStep(param, [][]float64{{2, 0}, {0, 4}})
	trainer, err := NewOptimizerTrainer(1, 2, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithGradientAccumulationSteps(2))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Satu langkah optimizer dengan gradien rata-rata grup: -mean([2,0],[0,4]).
	assertPolicyValues(t, "parameter setelah akumulasi", readPolicyParam(t, param), []float64{-1, -2})
	if progress := trainer.Progress(); progress.Step != 2 {
		t.Fatalf("Progress.Step = %d, want 2 micro-batch selesai", progress.Step)
	}
}

func TestOptimizerTrainerAccumulationPartialGroup(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	step := gradInjectionStep(param, [][]float64{{2, 0}, {0, 4}, {1, 1}})
	trainer, err := NewOptimizerTrainer(1, 3, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithGradientAccumulationSteps(2))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Grup 1 (2 micro): langkah -mean = [-1,-2]. Grup parsial (1 micro,
	// skala 1/1): langkah -[1,1]. Total [-2,-3].
	assertPolicyValues(t, "parameter grup parsial", readPolicyParam(t, param), []float64{-2, -3})
}

func TestOptimizerTrainerLossScalerSkipsNonFinite(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()
	scaler, err := NewLossScaler(2, 100)
	if err != nil {
		t.Fatalf("NewLossScaler: %v", err)
	}

	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		nnCtx := NNContextFromContext(ctx)
		if nnCtx == nil {
			return 0, errors.New("nn context tidak tersedia")
		}
		variable, err := nnCtx.Variable(param)
		if err != nil {
			return 0, err
		}
		grad := []float64{2, 0}
		if batchIndex == 0 {
			grad = []float64{math.Inf(1), 0}
		}
		gradTensor, err := tensor.From[float64](grad, 2)
		if err != nil {
			return 0, err
		}
		if err := variable.SetGrad(gradTensor); err != nil {
			gradTensor.Close()
			return 0, err
		}
		return 0.5, nil
	}
	trainer, err := NewOptimizerTrainer(1, 2, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithLossScaler(scaler))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Batch pertama (Inf) dilewati; batch kedua melangkah penuh karena
	// skala sudah dikecilkan ke 1 oleh backoff.
	assertPolicyValues(t, "parameter setelah skip", readPolicyParam(t, param), []float64{-2, 0})
	if scaler.Scale() != 1 {
		t.Fatalf("skala setelah backoff = %g, want 1", scaler.Scale())
	}
}

func TestOptimizerTrainerClipValueOption(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	step := gradInjectionStep(param, [][]float64{{10, 0}})
	trainer, err := NewOptimizerTrainer(1, 1, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithGradientClipValue(2))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	assertPolicyValues(t, "parameter setelah clip nilai", readPolicyParam(t, param), []float64{-2, 0})
}

func TestNNContextFromContextMissing(t *testing.T) {
	if got := NNContextFromContext(context.Background()); got != nil {
		t.Fatalf("NNContextFromContext polos = %v, want nil", got)
	}
	if got := NNContextFromContext(nil); got != nil {
		t.Fatalf("NNContextFromContext nil = %v, want nil", got)
	}
}
