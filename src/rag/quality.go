package rag

import (
	"strings"
)

// RecallAtK menghitung fraksi dokumen relevan yang muncul dalam k hasil
// pertama. Ranking yang lebih pendek dari k dihitung apa adanya.
func RecallAtK(ranked []string, relevant map[string]bool, k int) float64 {
	if k <= 0 || len(relevant) == 0 {
		return 0
	}
	hits := 0
	seen := make(map[string]bool)
	for i, id := range ranked {
		if i >= k {
			break
		}
		if relevant[id] && !seen[id] {
			seen[id] = true
			hits++
		}
	}
	return float64(hits) / float64(len(relevant))
}

// PrecisionAtK menghitung fraksi k hasil pertama yang relevan. Penyebutnya
// selalu k (bukan jumlah hasil aktual), sehingga hasil pendek dihukum.
func PrecisionAtK(ranked []string, relevant map[string]bool, k int) float64 {
	if k <= 0 {
		return 0
	}
	hits := 0
	seen := make(map[string]bool)
	for i, id := range ranked {
		if i >= k {
			break
		}
		if relevant[id] && !seen[id] {
			seen[id] = true
			hits++
		}
	}
	return float64(hits) / float64(k)
}

// ReciprocalRank mengembalikan 1/peringkat (1-based) hasil relevan pertama,
// atau 0 bila tidak ada yang relevan dalam ranking.
func ReciprocalRank(ranked []string, relevant map[string]bool) float64 {
	for i, id := range ranked {
		if relevant[id] {
			return 1 / float64(i+1)
		}
	}
	return 0
}

// DedupHits menghapus hit duplikat berdasarkan ID, mempertahankan
// kemunculan pertama (urusan terbaik sesuai urutan masuk).
func DedupHits(hits []SearchHit) []SearchHit {
	seen := make(map[string]bool, len(hits))
	out := make([]SearchHit, 0, len(hits))
	for _, hit := range hits {
		if seen[hit.ID] {
			continue
		}
		seen[hit.ID] = true
		out = append(out, hit)
	}
	return out
}

// GroundingStatus adalah klasifikasi grounding satu Answer.
type GroundingStatus string

const (
	GroundingSupported   GroundingStatus = "supported"
	GroundingUnsupported GroundingStatus = "unsupported"
	GroundingAbstained   GroundingStatus = "abstained"
)

// GroundingReport adalah hasil CheckGrounding: status, jumlah sitasi
// penyebab, dan jumlah klaim kalimat pada teks jawaban.
type GroundingReport struct {
	Status    GroundingStatus
	Citations int
	Claims    int
}

// Supported melaporkan apakah jawaban terklasifikasi supported.
func (r GroundingReport) Supported() bool { return r.Status == GroundingSupported }

// CheckGrounding mengklasifikasikan jawaban sebagai abstained (tidak ada
// klaim), unsupported (ada klaim tanpa sitasi), atau supported (ada klaim
// dan sitasi). Pemeriksaan ini adalah linkage keberadaan bukti di level
// jawaban, bukan verifikasi entailment per klaim — penilai per-klaim yang
// sesungguhnya adalah tanggung jawab aplikasi di luar hook validasi.
func CheckGrounding(answer Answer) GroundingReport {
	claims := countClaims(answer.Text)
	if answer.Abstained || strings.TrimSpace(answer.Text) == "" {
		return GroundingReport{Status: GroundingAbstained, Citations: len(answer.Citations), Claims: claims}
	}
	if len(answer.Citations) == 0 {
		return GroundingReport{Status: GroundingUnsupported, Claims: claims}
	}
	return GroundingReport{Status: GroundingSupported, Citations: len(answer.Citations), Claims: claims}
}

func countClaims(text string) int {
	parts := strings.FieldsFunc(text, func(r rune) bool {
		return r == '.' || r == '\n'
	})
	count := 0
	for _, part := range parts {
		if strings.TrimSpace(part) != "" {
			count++
		}
	}
	return count
}
