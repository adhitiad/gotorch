package training

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/tensor"
)

// refMeanLogProb adalah referensi independen sequenceLogProb untuk test
// finite-difference (float64, definisi sama: rata-rata log-prob token
// completion dari posisi promptLen-1).
func refMeanLogProb(logits []float64, seqLen, vocab int, ids []int64, promptLen int) float64 {
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := len(ids) - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	var total float64
	var count int
	for s := start; s < end; s++ {
		target := int(ids[s+1])
		if target < 0 || target >= vocab {
			continue
		}
		base := s * vocab
		maxLogit := logits[base]
		for _, v := range logits[base : base+vocab] {
			if v > maxLogit {
				maxLogit = v
			}
		}
		var sumExp float64
		for _, v := range logits[base : base+vocab] {
			sumExp += math.Exp(v - maxLogit)
		}
		total += logits[base+target] - maxLogit - math.Log(sumExp)
		count++
	}
	if count == 0 {
		return 0
	}
	return total / float64(count)
}

func float32Var(t *testing.T, tape *autograd.Tape, values []float64, dims ...int64) *autograd.Variable {
	t.Helper()
	converted := make([]float32, len(values))
	for i, v := range values {
		converted[i] = float32(v)
	}
	tensorValue, err := tensor.From(converted, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	variable, err := tape.NewVariable(tensorValue, false)
	_ = tensorValue.Close()
	if err != nil {
		t.Fatalf("NewVariable: %v", err)
	}
	return variable
}

// TestDPOLossFiniteDifference memverifikasi gradien analitik DPO terhadap
// gradien numerik dari objective yang didefinisikan independen di test.
func TestDPOLossFiniteDifference(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	const vocab = 4
	dims := []int64{1, 3, vocab}
	chosenIDs := []int64{9, 1, 2}
	rejectedIDs := []int64{9, 3, 1}
	promptLen := 1
	beta := 0.3

	policyChosenLogits := []float64{0.2, 1.0, -0.5, 0.3, -1.0, 0.4, 1.7, 0.1, 0.6, -0.2, 0.9, 0.0}
	policyRejectedLogits := []float64{-0.3, 0.7, 0.2, 1.1, 0.9, -0.6, 0.1, 0.5, 0.0, 1.3, -0.4, 0.8}
	refChosenLogits := []float64{0.1, 0.9, -0.4, 0.2, -0.8, 0.3, 1.5, 0.2, 0.5, -0.1, 0.7, 0.1}
	refRejectedLogits := []float64{-0.2, 0.6, 0.3, 1.0, 0.8, -0.5, 0.0, 0.4, 0.1, 1.2, -0.3, 0.7}

	refChosen := refMeanLogProb(refChosenLogits, 3, vocab, chosenIDs, promptLen)
	refRejected := refMeanLogProb(refRejectedLogits, 3, vocab, rejectedIDs, promptLen)

	objective := func(policyChosen, policyRejected []float64) float64 {
		pc := refMeanLogProb(policyChosen, 3, vocab, chosenIDs, promptLen)
		pr := refMeanLogProb(policyRejected, 3, vocab, rejectedIDs, promptLen)
		logRatio := beta * ((pc - refChosen) - (pr - refRejected))
		return -math.Log(1 / (1 + math.Exp(-logRatio)))
	}

	pc := refMeanLogProb(policyChosenLogits, 3, vocab, chosenIDs, promptLen)
	pr := refMeanLogProb(policyRejectedLogits, 3, vocab, rejectedIDs, promptLen)
	chosenVar := float32Var(t, tape, policyChosenLogits, dims...)
	rejectedVar := float32Var(t, tape, policyRejectedLogits, dims...)
	loss, gradChosen, gradRejected, err := computeDPOLoss(pc, pr, refChosen, refRejected, chosenVar, rejectedVar, dims, dims, chosenIDs, rejectedIDs, promptLen, beta)
	if err != nil {
		t.Fatalf("computeDPOLoss: %v", err)
	}
	if want := objective(policyChosenLogits, policyRejectedLogits); math.Abs(loss-want) > 1e-6 {
		t.Fatalf("loss = %g, want referensi %g", loss, want)
	}

	const eps = 1e-3
	check := func(name string, logits []float64, grad []float32, rejected bool) {
		for i := range logits {
			plus := append([]float64(nil), logits...)
			minus := append([]float64(nil), logits...)
			plus[i] += eps
			minus[i] -= eps
			var numeric float64
			if rejected {
				numeric = (objective(policyChosenLogits, plus) - objective(policyChosenLogits, minus)) / (2 * eps)
			} else {
				numeric = (objective(plus, policyRejectedLogits) - objective(minus, policyRejectedLogits)) / (2 * eps)
			}
			if diff := math.Abs(float64(grad[i]) - numeric); diff > 2e-3 {
				t.Fatalf("%s grad[%d] = %g, want numerik %g (selisih %g)", name, i, grad[i], numeric, diff)
			}
		}
	}
	check("chosen", policyChosenLogits, gradChosen, false)
	check("rejected", policyRejectedLogits, gradRejected, true)
}

// TestPPOGradFiniteDifference memverifikasi computePPOGrad terhadap
// objective J(z) = (klCoef-advantage)*meanLogProb(z) - entropyCoef*meanEntropy(z)
// yang gradiennya adalah yang diklaim implementasi.
func TestPPOGradFiniteDifference(t *testing.T) {
	const vocab = 3
	const seqLen = 3
	dims := []int64{1, seqLen, vocab}
	ids := []int64{5, 1, 2}
	promptLen := 1
	advantage := 0.7
	klCoef := 0.3
	entropyCoef := 0.05

	logits := []float64{0.3, 1.2, -0.4, -0.7, 0.2, 0.9, 0.1, -0.3, 0.6}
	objective := func(z []float64) float64 {
		meanLogp := refMeanLogProb(z, seqLen, vocab, ids, promptLen)
		// Entropi hanya atas posisi yang dinilai loop gradien
		// (s = promptLen-1 .. len(ids)-2); refMeanLogProb memakai rentang
		// yang sama, dan entropi referensi di bawah memakai posisi yang
		// sama persis agar konsisten.
		entropy := 0.0
		count := 0
		for s := promptLen - 1; s < len(ids)-1; s++ {
			base := s * vocab
			maxLogit := z[base]
			for _, v := range z[base : base+vocab] {
				if v > maxLogit {
					maxLogit = v
				}
			}
			var sumExp float64
			for _, v := range z[base : base+vocab] {
				sumExp += math.Exp(v - maxLogit)
			}
			logSumExp := math.Log(sumExp)
			var posEntropy float64
			for _, v := range z[base : base+vocab] {
				logp := v - maxLogit - logSumExp
				p := math.Exp(logp)
				if p > 0 {
					posEntropy -= p * logp
				}
			}
			entropy += posEntropy
			count++
		}
		if count > 0 {
			entropy /= float64(count)
		}
		return (klCoef-advantage)*meanLogp - entropyCoef*entropy
	}

	asFloat32 := make([]float32, len(logits))
	for i, v := range logits {
		asFloat32[i] = float32(v)
	}
	grad := computePPOGrad(asFloat32, dims, ids, promptLen, advantage, klCoef, entropyCoef)
	if grad == nil {
		t.Fatal("computePPOGrad mengembalikan nil")
	}

	const eps = 1e-3
	for i := range logits {
		plus := append([]float64(nil), logits...)
		minus := append([]float64(nil), logits...)
		plus[i] += eps
		minus[i] -= eps
		numeric := (objective(plus) - objective(minus)) / (2 * eps)
		if diff := math.Abs(float64(grad[i]) - numeric); diff > 2e-3 {
			t.Fatalf("grad[%d] = %g, want numerik %g (selisih %g)", i, grad[i], numeric, diff)
		}
	}
}

func TestRewardLossStableAndGradient(t *testing.T) {
	// Logit ekstrem: loss softplus tetap finite dan benar.
	if got := computeRewardLoss(0, 1000); math.Abs(got-1000) > 1e-9 {
		t.Fatalf("loss(0,1000) = %g, want 1000", got)
	}
	if got := computeRewardLoss(1000, 0); got < 0 || got > 1e-9 {
		t.Fatalf("loss(1000,0) = %g, want ~0", got)
	}
	// Nilai tengah terhadap definisi langsung.
	want := -math.Log(1 / (1 + math.Exp(-2)))
	if got := computeRewardLoss(3, 1); math.Abs(got-want) > 1e-12 {
		t.Fatalf("loss(3,1) = %g, want %g", got, want)
	}
	// Gradien w.r.t. chosen = sigmoid(rc-rr)-1 (dipakai trainStep).
	chosen, rejected := 0.3, -0.7
	eps := 1e-6
	numeric := (computeRewardLoss(chosen+eps, rejected) - computeRewardLoss(chosen-eps, rejected)) / (2 * eps)
	if analytic := sigmoid(chosen-rejected) - 1; math.Abs(analytic-numeric) > 1e-6 {
		t.Fatalf("gradien reward = %g, want numerik %g", analytic, numeric)
	}
}
