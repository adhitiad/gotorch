package nn

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func snapshotValues(t *testing.T, p *Parameter) []float64 {
	t.Helper()
	snap, err := p.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	defer snap.Close()
	return tensorValues(t, snap)
}

// T27.4: Conv2D pada level layer (bukan hanya operasi) terhubung ke Tape
// inti melalui OpConv2D — dengan dan tanpa bias — dan gradiennya analitik
// terhadap input, weight, dan bias pada kernel 1x1.
func TestT274Conv2DLayerEndToEnd(t *testing.T) {
	for _, useBias := range []bool{true, false} {
		name := "with_bias"
		if !useBias {
			name = "without_bias"
		}
		t.Run(name, func(t *testing.T) {
			layer, err := NewConv2D("conv", Conv2DConfig{
				InChannels: 1, OutChannels: 1, KernelH: 1, KernelW: 1,
				Stride: 1, DType: dtype.Float64, Bias: useBias,
			})
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = layer.Close() }()
			w0 := snapshotValues(t, layer.Weight)[0]

			tape, ctx := newTestContext(t)
			defer tape.Close()
			inputT := newTestTensor(t, dtype.Float64, []int64{1, 1, 2, 2}, []float64{1, 2, 3, 4})
			defer inputT.Close()
			input, err := tape.NewVariable(inputT, true)
			if err != nil {
				t.Fatal(err)
			}
			if ctx.HasGradient(layer.Weight) {
				t.Fatal("weight gradient exists before backward")
			}
			out, err := layer.Forward(ctx, input)
			if err != nil {
				t.Fatal(err)
			}
			loss, err := tape.Sum(out)
			if err != nil {
				t.Fatal(err)
			}
			if err := tape.Backward(context.Background(), loss); err != nil {
				t.Fatalf("backward through Conv2D layer (bias=%v): %v", useBias, err)
			}
			gradW, err := ctx.Gradient(layer.Weight)
			if err != nil {
				t.Fatal(err)
			}
			defer gradW.Close()
			// dL/dw = sum(input) = 10 untuk kernel 1x1 dan upstream ones.
			assertClose(t, "conv gradWeight", tensorValues(t, gradW), []float64{10}, 1e-12)
			gradIn, err := input.Grad()
			if err != nil {
				t.Fatal(err)
			}
			defer gradIn.Close()
			assertClose(t, "conv gradInput", tensorValues(t, gradIn), []float64{w0, w0, w0, w0}, 1e-12)
			if useBias {
				if layer.Bias == nil {
					t.Fatal("bias parameter missing")
				}
				gradB, err := ctx.Gradient(layer.Bias)
				if err != nil {
					t.Fatal(err)
				}
				defer gradB.Close()
				assertClose(t, "conv gradBias", tensorValues(t, gradB), []float64{4}, 1e-12)
			} else if layer.Bias != nil {
				t.Fatal("bias parameter present despite Bias=false")
			}
		})
	}
}

// T27.4: gradien Conv2D kernel 2x2 pada level layer cocok dengan perhitungan
// analitik naif yang independen di dalam test.
func TestT274Conv2DLayerGradcheck2x2(t *testing.T) {
	layer, err := NewConv2D("conv", Conv2DConfig{
		InChannels: 1, OutChannels: 1, KernelH: 2, KernelW: 2,
		Stride: 1, DType: dtype.Float64, Bias: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = layer.Close() }()
	w := snapshotValues(t, layer.Weight) // 2x2, row-major
	bias := snapshotValues(t, layer.Bias)

	inputVals := []float64{0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3} // 3x3
	// Ekspektasi naif untuk loss = Sum(conv) dengan upstream ones.
	wantGradW := make([]float64, 4)
	wantGradIn := make([]float64, 9)
	for oh := 0; oh < 2; oh++ {
		for ow := 0; ow < 2; ow++ {
			for kh := 0; kh < 2; kh++ {
				for kw := 0; kw < 2; kw++ {
					wantGradW[kh*2+kw] += inputVals[(oh+kh)*3+(ow+kw)]
					wantGradIn[(oh+kh)*3+(ow+kw)] += w[kh*2+kw]
				}
			}
		}
	}
	_ = bias

	tape, ctx := newTestContext(t)
	defer tape.Close()
	inputT := newTestTensor(t, dtype.Float64, []int64{1, 1, 3, 3}, inputVals)
	defer inputT.Close()
	input, err := tape.NewVariable(inputT, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	outVal := mustValue(t, out)
	assertClose(t, "conv2x2 forward", tensorValues(t, outVal), []float64{
		inputVals[0]*w[0] + inputVals[1]*w[1] + inputVals[3]*w[2] + inputVals[4]*w[3] + bias[0],
		inputVals[1]*w[0] + inputVals[2]*w[1] + inputVals[4]*w[2] + inputVals[5]*w[3] + bias[0],
		inputVals[3]*w[0] + inputVals[4]*w[1] + inputVals[6]*w[2] + inputVals[7]*w[3] + bias[0],
		inputVals[4]*w[0] + inputVals[5]*w[1] + inputVals[7]*w[2] + inputVals[8]*w[3] + bias[0],
	}, 1e-12)
	_ = outVal.Close()

	loss, err := tape.Sum(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	gradW, err := ctx.Gradient(layer.Weight)
	if err != nil {
		t.Fatal(err)
	}
	defer gradW.Close()
	assertClose(t, "conv2x2 gradWeight", tensorValues(t, gradW), wantGradW, 1e-12)
	gradB, err := ctx.Gradient(layer.Bias)
	if err != nil {
		t.Fatal(err)
	}
	defer gradB.Close()
	assertClose(t, "conv2x2 gradBias", tensorValues(t, gradB), []float64{4}, 1e-12)
	gradIn, err := input.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradIn.Close()
	assertClose(t, "conv2x2 gradInput", tensorValues(t, gradIn), wantGradIn, 1e-12)
}

// T27.4: lifecycle gradien parameter Linear lintas training step — tape dan
// context baru per step tidak mengakumulasi gradien antar-step, bobot tidak
// berubah tanpa optimizer, dan ZeroGrad pada tape yang sama memulihkan
// gradien tunggal (bukan ganda) pada backward berikutnya.
func TestT274LinearParameterLifecycle(t *testing.T) {
	ctx := context.Background()
	layer, err := NewLinear("fc", LinearConfig{In: 3, Out: 2, DType: dtype.Float64, Bias: true})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = layer.Close() }()
	initialWeight := snapshotValues(t, layer.Weight)

	inputT := newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	defer inputT.Close()
	// loss = Sum(x@W^T + b): gradW = col sums of x per out row; gradB = batch.
	wantGradW := []float64{5, 7, 9, 5, 7, 9}
	wantGradB := []float64{2, 2}

	for step := 0; step < 3; step++ {
		tape, nctx := newTestContext(t)
		input, err := tape.NewVariable(inputT, false)
		if err != nil {
			t.Fatal(err)
		}
		out, err := layer.Forward(nctx, input)
		if err != nil {
			t.Fatal(err)
		}
		if nctx.HasGradient(layer.Weight) {
			t.Fatalf("step %d: weight gradient exists before backward", step)
		}
		loss, err := tape.Sum(out)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		gradW, err := nctx.Gradient(layer.Weight)
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "linear gradWeight", tensorValues(t, gradW), wantGradW, 1e-12)
		_ = gradW.Close()
		gradB, err := nctx.Gradient(layer.Bias)
		if err != nil {
			t.Fatal(err)
		}
		assertClose(t, "linear gradBias", tensorValues(t, gradB), wantGradB, 1e-12)
		_ = gradB.Close()
		if err := tape.Close(); err != nil {
			t.Fatal(err)
		}
	}
	assertClose(t, "weight unchanged without optimizer", snapshotValues(t, layer.Weight), initialWeight, 0)

	// Zeroing pada tape yang sama: gradien hilang, backward berikut tidak
	// menggandakan.
	tape, nctx := newTestContext(t)
	defer tape.Close()
	input, err := tape.NewVariable(inputT, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := layer.Forward(nctx, input)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	if err := tape.ZeroGrad(); err != nil {
		t.Fatal(err)
	}
	if nctx.HasGradient(layer.Weight) {
		t.Fatal("weight gradient exists after ZeroGrad")
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	gradW, err := nctx.Gradient(layer.Weight)
	if err != nil {
		t.Fatal(err)
	}
	defer gradW.Close()
	assertClose(t, "linear gradWeight after zeroing", tensorValues(t, gradW), wantGradW, 1e-12)
}
