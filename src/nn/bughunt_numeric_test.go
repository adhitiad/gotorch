package nn

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi C1: gradien prefix ConcatTime untuk batch > 1 harus
// mengambil segmen prefix tiap baris (bukan satu blok kontinu di
// awal gradOutput yang menyertakan segmen prompt baris pertama).
func TestConcatTimeBackwardBatchPrefixGradient(t *testing.T) {
	grad := newTestTensor(t, dtype.Float64, []int64{2, 4, 2},
		[]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
	defer grad.Close()
	prefix := newTestTensor(t, dtype.Float64, []int64{2, 2, 2},
		[]float64{1, 2, 3, 4, 5, 6, 7, 8})
	defer prefix.Close()
	prompt := newTestTensor(t, dtype.Float64, []int64{2, 2},
		[]float64{0.25, -0.5, 1, 1.5})
	defer prompt.Close()

	grads, err := concatTimeBackward(context.Background(), grad,
		[]*tensor.Tensor{prefix, prompt}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer grads[0].Close()
	defer grads[1].Close()

	gotPrefix := tensorValues(t, grads[0])
	wantPrefix := []float64{1, 2, 3, 4, 9, 10, 11, 12}
	for i := range wantPrefix {
		if gotPrefix[i] != wantPrefix[i] {
			t.Fatalf("grad prefix = %v, want %v", gotPrefix, wantPrefix)
		}
	}
	gotPrompt := tensorValues(t, grads[1])
	wantPrompt := []float64{18, 20, 22, 24}
	for i := range wantPrompt {
		if gotPrompt[i] != wantPrompt[i] {
			t.Fatalf("grad prompt = %v, want %v", gotPrompt, wantPrompt)
		}
	}
}

// Regresi C2: fan_out untuk bobot konvolusi harus menyertakan
// faktor bidang reseptif kernel (PyTorch: fan_out = out * receptive),
// bukan hanya out_channels.
func TestFanInOutConvReceptiveField(t *testing.T) {
	weight := newTestTensor(t, dtype.Float32, []int64{8, 4, 3, 3},
		make([]float64, 8*4*3*3))
	defer weight.Close()
	fanIn, fanOut, err := fanInOut(weight)
	if err != nil {
		t.Fatal(err)
	}
	// fan_in = in_channels * 3 * 3 = 36; fan_out = out_channels * 9 = 72.
	if fanIn != 36 || fanOut != 72 {
		t.Fatalf("fanInOut(conv 8x4x3x3) = (%d, %d), want (36, 72)", fanIn, fanOut)
	}
}

// Regresi C3: LogSoftmax harus memakai log-sum-exp langsung, bukan
// log(probabilitas) yang underflow ke -Inf untuk logit yang sangat
// kecil relatif terhadap maksimum.
func TestLogSoftmaxExtremeLogitsFinite(t *testing.T) {
	input := tensorData{
		values: []float64{0, -1000, -2000},
		dtype:  dtype.Float64,
		dims:   []int64{1, 3},
	}
	out, err := logSoftmaxForward(input)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0, -1000, -2000}
	for i := range want {
		if math.IsInf(out.values[i], 0) || math.IsNaN(out.values[i]) ||
			math.Abs(out.values[i]-want[i]) > 1e-9 {
			t.Fatalf("logsoftmax = %v, want approx %v", out.values, want)
		}
	}
}

// Regresi C3 (baris tak-hingga): baris berisi NaN harus ditolak
// (bukan menjadi uniform senyap), dan baris dengan +Inf memakai
// semantik batas (berbagi rata antar entri +Inf).
func TestSoftmaxRowNaNAndInf(t *testing.T) {
	nanRow := tensorData{
		values: []float64{math.NaN(), math.NaN()},
		dtype:  dtype.Float64,
		dims:   []int64{1, 2},
	}
	if _, _, err := softmaxProbs(nanRow); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("softmaxProbs(NaN row) err = %v, want ErrInvalidArgument", err)
	}
	infRow := tensorData{
		values: []float64{math.Inf(1), 0, math.Inf(1)},
		dtype:  dtype.Float64,
		dims:   []int64{1, 3},
	}
	logOut, probs, err := softmaxProbs(infRow)
	if err != nil {
		t.Fatal(err)
	}
	wantProbs := []float64{0.5, 0, 0.5}
	for i := range wantProbs {
		if probs.values[i] != wantProbs[i] {
			t.Fatalf("softmax(+Inf row) probs = %v, want %v", probs.values, wantProbs)
		}
	}
	if math.Abs(logOut.values[0]+math.Log(2)) > 1e-12 || !math.IsInf(logOut.values[1], -1) {
		t.Fatalf("logsoftmax(+Inf row) = %v, want [-log2 -Inf -log2]", logOut.values)
	}
}

// Regresi C7: kernel yang lebih besar satu dari input (dengan
// padding 0) harus ditolak walau stride >= 2; pembagian integer
// yang terpotong ke nol pada numeror negatif sebelumnya melewatkannya
// dan jendela terpotong diam-diam.
func TestPoolConvKernelTooLargeByOneStride2(t *testing.T) {
	input := tensorData{
		values: make([]float64, 16),
		dtype:  dtype.Float64,
		dims:   []int64{1, 1, 4, 4},
	}
	if _, err := poolLayout(input, []int64{5, 5, 2, 0}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("poolLayout kernel 5 on 4 stride2 err = %v, want ErrInvalidShape", err)
	}
	weight := tensorData{
		values: make([]float64, 25),
		dtype:  dtype.Float64,
		dims:   []int64{1, 1, 5, 5},
	}
	if _, err := convLayout(input, weight, []int64{2, 0}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("convLayout kernel 5 on 4 stride2 err = %v, want ErrInvalidShape", err)
	}
	// Kernel yang pas tetap diterima.
	if _, err := poolLayout(input, []int64{4, 4, 2, 0}); err != nil {
		t.Fatalf("poolLayout kernel 4 on 4 stride2: %v", err)
	}
	if _, err := convLayout(input, tensorData{
		values: make([]float64, 16), dtype: dtype.Float64, dims: []int64{1, 1, 4, 4},
	}, []int64{2, 0}); err != nil {
		t.Fatalf("convLayout kernel 4 on 4 stride2: %v", err)
	}
}
