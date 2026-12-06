package transformer

import (
	"math"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Nilai golden di file ini dipin dari implementasi saat ini dengan seed dan
// konfigurasi eksplisit (dibangkitkan Go 1.27.x, Windows AMD64). Fungsinya
// pin regresi: perubahan numerik/semantik apa pun yang menggeser output
// model konstruksi harus terlihat di sini. Ini bukan paritas terhadap
// model referensi eksternal.

// goldenLogitsTolerance mengembalikan batas drift absolut nilai golden.
// Nilai dipin di Windows AMD64; jalur amd64 memakai batas ketat karena
// aritmetika float Go deterministik pada arsitektur yang sama. arm64
// memakai hedge 2e-5 untuk perbedaan FMA/fungsi transendental lintas
// platform. Margin argmax diuji terpisah agar toleransi ini tidak pernah
// cukup untuk membalik keputusan greedy.
func goldenLogitsTolerance() float64 {
	if runtime.GOARCH == "amd64" {
		return 1e-6
	}
	return 2e-5
}

// goldenLogits adalah logits [1,4,11] untuk konfigurasi tiny di bawah dengan
// token [1 4 2 7].
var goldenLogits = []float32{
	-0.0320917, 0.811115, -1.5705315, -2.723592, 0.9623024,
	0.52873385, -0.09986234, -1.3470088, 0.64472383, -1.928761,
	0.17853831, -2.4682791, 0.96171886, -0.31962383, 0.36680943,
	0.27427047, 1.1537491, -0.7001584, 0.38723314, 1.3938861,
	-0.7390027, -0.21631232, -1.3926256, -0.25018036, 2.0938601,
	3.2549756, -1.9067233, -0.61265486, 0.47691685, 0.14033298,
	0.20328082, 0.9223902, -0.8385817, -1.2259141, 1.5988212,
	-1.7845554, 1.3153216, 1.0740687, -1.5105243, 0.60332215,
	-1.3247068, -0.7023769, -0.12362963, 0.92942196,
}

func tinyGoldenModel(t *testing.T) *DecoderOnlyModel {
	t.Helper()
	desc, ok := LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	model, err := NewDecoderOnlyModel("model", desc, ModelConfig{
		VocabularySize: 11, HiddenDim: 8, Layers: 2, QueryHeads: 2, KeyValueHeads: 1,
		IntermediateDim: 16, MaxSeqLen: 16, DType: dtype.Float32, RNG: nn.NewRNG(7),
	})
	if err != nil {
		t.Fatal(err)
	}
	return model
}

// minArgmaxMargin mengembalikan selisih terkecil top1-top2 di seluruh
// posisi untuk logits datar [positions, vocabulary].
func minArgmaxMargin(values []float32, vocabulary int) float64 {
	if vocabulary <= 0 || len(values) == 0 || len(values)%vocabulary != 0 {
		return 0
	}
	minMargin := math.Inf(1)
	for start := 0; start < len(values); start += vocabulary {
		top, second := math.Inf(-1), math.Inf(-1)
		for _, value := range values[start : start+vocabulary] {
			score := float64(value)
			if score > top {
				second = top
				top = score
			} else if score > second {
				second = score
			}
		}
		if margin := top - second; margin < minMargin {
			minMargin = margin
		}
	}
	return minMargin
}

func forwardTokensRaw(t *testing.T, model *DecoderOnlyModel, tokens []int64) []float32 {
	t.Helper()
	tape, ctx := newTestTape(t)
	defer tape.Close()
	tokenTensor, err := tensor.From(tokens, int64(1), int64(len(tokens)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	input := newVariable(t, tape, tokenTensor, false)
	output, err := model.Forward(ctx, input, nil)
	if err != nil {
		t.Fatal(err)
	}
	value, err := output.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func TestGoldenDecoderOnlyForward(t *testing.T) {
	model := tinyGoldenModel(t)
	defer model.Close()
	got := forwardTokensRaw(t, model, []int64{1, 4, 2, 7})
	if len(got) != len(goldenLogits) {
		t.Fatalf("golden logits length = %d, want %d", len(got), len(goldenLogits))
	}
	maxDiff := 0.0
	for i := range goldenLogits {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("golden logit[%d] is not finite: %v", i, got[i])
		}
		diff := math.Abs(float64(got[i] - goldenLogits[i]))
		if diff > maxDiff {
			maxDiff = diff
		}
	}
	// Toleransi mengakomodasi perbedaan FMA lintas platform (amd64/arm64);
	// nilai yang dipin dibangkitkan di Windows AMD64.
	tolerance := goldenLogitsTolerance()
	if maxDiff > tolerance {
		t.Fatalf("golden forward drifted: max abs diff = %v, tolerance = %v (got %v)", maxDiff, tolerance, got)
	}
	// Margin top1-top2 harus jauh di atas toleransi drift agar perubahan
	// kecil tidak membalik argmax (dan keputusan greedy) tanpa terdeteksi.
	margin := minArgmaxMargin(got, 11)
	if margin <= 2*tolerance {
		t.Fatalf("golden argmax margin = %v, must exceed 2x tolerance %v", margin, tolerance)
	}
	t.Logf("golden forward max abs diff = %g, min argmax margin = %g, tolerance = %g", maxDiff, margin, tolerance)
	// Determinisme: forward kedua identik persis pada host yang sama.
	again := forwardTokensRaw(t, model, []int64{1, 4, 2, 7})
	for i := range got {
		if again[i] != got[i] {
			t.Fatalf("forward not deterministic at %d: %v vs %v", i, again[i], got[i])
		}
	}
}

func TestDecoderOnlyLongContextRejected(t *testing.T) {
	model := tinyGoldenModel(t)
	defer model.Close()
	// 20 token melampaui MaxSeqLen=16 (RoPE): harus error eksplisit, bukan
	// panic atau pemotongan diam-diam.
	tape, ctx := newTestTape(t)
	defer tape.Close()
	long := make([]int64, 20)
	for i := range long {
		long[i] = int64(i % 11)
	}
	tokenTensor, err := tensor.From(long, int64(1), int64(len(long)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	input := newVariable(t, tape, tokenTensor, false)
	if _, err := model.Forward(ctx, input, nil); err == nil {
		t.Fatal("sequence longer than MaxSeqLen must be rejected explicitly")
	}
}
