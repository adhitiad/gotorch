package training

import (
	"math"
)

// computePPOGrad menghitung gradient w.r.t. logits dari objective
// satu-pass on-policy yang dilaporkan trainStep:
//
//	J = -advantage * meanLogProb + klCoef * meanLogProb - entropyCoef * meanEntropy
//
// (rasio PPO bernilai 1 pada titik evaluasi karena policy lama adalah
// policy saat ini, sehingga clipping rasio tidak aktif dan tidak ada
// suku clamp elemen; klCoef yang adaptif dibaca pemanggil per langkah).
// Untuk setiap posisi target: d(meanLogProb)/dz_i = (1{i==target} - p_i)/n
// dan d(-meanEntropy)/dz_i = p_i*(logp_i + H_pos)/n, sehingga totalnya
// (klCoef-advantage)*(1{i==target}-p_i)/n + entropyCoef*p_i*(logp_i+H_pos)/n.
// Nilai dikembalikan nil bila bentuk logits tidak valid.
func computePPOGrad(logits []float32, dims []int64, ids []int64, promptLen int, advantage, klCoef, entropyCoef float64) []float32 {
	if len(dims) < 3 || len(logits) == 0 {
		return nil
	}
	seqLen := int(dims[len(dims)-2])
	vocabSize := int(dims[len(dims)-1])
	if seqLen <= 0 || vocabSize <= 0 {
		return nil
	}
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := len(ids) - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	coef := klCoef - advantage
	grad := make([]float32, len(logits))
	var count int
	for s := start; s < end; s++ {
		target := int(ids[s+1])
		if target < 0 || target >= vocabSize {
			continue
		}
		base := s * vocabSize
		if base+vocabSize > len(logits) {
			break
		}
		slice := logits[base : base+vocabSize]
		maxLogit := slice[0]
		for _, v := range slice {
			if v > maxLogit {
				maxLogit = v
			}
		}
		var sumExp float64
		exps := make([]float64, vocabSize)
		for i, v := range slice {
			exps[i] = math.Exp(float64(v - maxLogit))
			sumExp += exps[i]
		}
		logSumExp := math.Log(sumExp)
		var posEntropy float64
		probs := make([]float64, vocabSize)
		for i := range probs {
			probs[i] = exps[i] / sumExp
			if probs[i] > 0 {
				posEntropy -= probs[i] * math.Log(probs[i])
			}
		}
		for i := 0; i < vocabSize; i++ {
			g := -probs[i]
			if i == target {
				g += 1.0
			}
			delta := coef * g
			if entropyCoef != 0 && probs[i] > 0 {
				logp := float64(slice[i]-maxLogit) - logSumExp
				delta += entropyCoef * probs[i] * (logp + posEntropy)
			}
			grad[base+i] += float32(delta)
		}
		count++
	}
	if count > 0 {
		scale := float32(1.0 / float64(count))
		for i := range grad {
			grad[i] *= scale
		}
	}
	return grad
}

// computePolicyEntropy menghitung rata-rata entropi softmax policy
// atas posisi completion yang dinilai gradien PPO (s dari
// promptLen-1 sampai min(idsLen-1, seqLen-1)), persis rentang loop
// computePPOGrad. Sebelumnya entropi dilaporkan dari loss
// dirata-rata atas semua posisi termasuk prompt sementara gradien
// entropinya hanya atas posisi completion, sehingga nilai loss
// dan gradiennya tidak konsisten (regresi C5).
func computePolicyEntropy(logits []float32, dims []int64, promptLen int, idsLen int) float64 {
	if len(dims) < 3 || len(logits) == 0 {
		return 0
	}
	seqLen := int(dims[len(dims)-2])
	vocabSize := int(dims[len(dims)-1])
	if seqLen <= 0 || vocabSize <= 0 {
		return 0
	}
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := idsLen - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	if end <= start {
		return 0
	}
	var totalEntropy float64
	var count int
	for s := start; s < end; s++ {
		base := s * vocabSize
		if base+vocabSize > len(logits) {
			break
		}
		slice := logits[base : base+vocabSize]
		maxLogit := slice[0]
		for _, v := range slice {
			if v > maxLogit {
				maxLogit = v
			}
		}
		var sumExp float64
		exps := make([]float64, vocabSize)
		for i, v := range slice {
			exps[i] = math.Exp(float64(v - maxLogit))
			sumExp += exps[i]
		}
		logSumExp := math.Log(sumExp)
		var entropy float64
		for i, v := range slice {
			logp := float64(v-maxLogit) - logSumExp
			p := exps[i] / sumExp
			if p > 0 {
				entropy -= p * logp
			}
		}
		totalEntropy += entropy
		count++
	}
	if count > 0 {
		return totalEntropy / float64(count)
	}
	return 0
}
