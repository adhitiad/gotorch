package multimodal

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regression sesi bug-hunt 2026-12-12 (domain kecil #12-#14).
func TestCosineHugeComponentsFinite(t *testing.T) {
	a := []float64{1e200, 1e200}
	b := []float64{1e200, -1e200}
	score, err := cosineWithZeroCheck(a, b)
	if err != nil {
		t.Fatalf("cosine komponen raksasa: %v", err)
	}
	if math.IsNaN(score) || math.IsInf(score, 0) || math.Abs(score) > 1e-9 {
		t.Fatalf("score=%v, want ~0 (ortogonal)", score)
	}
	if _, err := cosineWithZeroCheck([]float64{math.NaN()}, []float64{1}); err == nil {
		t.Fatal("komponen NaN harus ditolak")
	}
	if _, err := cosineMatrix([]float64{1, 2}, 2, 1, make([]float64, 1<<25), 1<<25); err == nil {
		t.Fatal("matriks skor raksasa harus ditolak sebelum alokasi")
	}
}

func TestSampleVideoFramesRejectsNonFiniteFPS(t *testing.T) {
	src, err := tensor.From([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, int64(1), int64(2), int64(2), int64(3))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	if _, _, err := SampleVideoFrames(src, VideoInfo{FPS: math.NaN(), FrameCount: 1}, 10, 10); err == nil {
		t.Fatal("FPS NaN harus ditolak")
	}
	if _, _, err := SampleVideoFrames(src, VideoInfo{FPS: math.Inf(1), FrameCount: 1}, 10, 10); err == nil {
		t.Fatal("FPS Inf harus ditolak")
	}
	if _, _, err := SampleVideoFrames(src, VideoInfo{FPS: 30, FrameCount: 1}, math.NaN(), 10); err == nil {
		t.Fatal("targetFPS NaN harus ditolak")
	}
}
