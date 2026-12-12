package interop

import (
	"context"
	"math"
	"path/filepath"
	"testing"
)

// TestPinnedQuantizedAssemblyForwardParity adalah gerbang T41.4: setiap
// format terpin dirakit lewat BuildAndLoadQuantizedDecoderOnlyModel dan
// logits posisi terakhir dibandingkan terhadap model dasar BF16 terpin
// yang dirakit lewat jalur dense TASK_32 yang sama. Korelasi logits dan
// argmax yang sama membuktikan assembly mempertahankan semantik model.
func TestPinnedQuantizedAssemblyForwardParity(t *testing.T) {
	root := t41PinnedPath(t, "")
	baseDir := filepath.Join(root, "base")
	baseConfig, err := ReadHuggingFaceConfigFile(filepath.Join(baseDir, "config.json"), DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("read base config: %v", err)
	}
	basePlan, err := ResolveHuggingFacePlan(baseConfig, nil)
	if err != nil {
		t.Fatalf("resolve base plan: %v", err)
	}
	baseModel, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), basePlan, baseDir, t41AssemblyOptions())
	if err != nil {
		t.Fatalf("assemble base model: %v", err)
	}
	// Prompt "The capital of France is" dalam token Qwen2.5: diturunkan
	// dari tokenizer.json terpin yang sama (normalizer NFC + split regex
	// GPT-2 + ByteLevel + BPE merges tokenizer.json) dengan implementasi
	// Python independen pada sesi T41.4; parser tokenizer GoTorch saat
	// ini hanya mendukung subset SmolLM2 (normalizer null) sehingga
	// tidak dapat mengurai tokenizer Qwen.
	prompt := []int64{785, 6722, 315, 9625, 374}
	baseLogits := forwardDecoderOnly(t, baseModel, prompt)
	baseArgmax, baseTop := t41LastArgmax(baseLogits, len(prompt), basePlan.VocabularySize)
	// Bebaskan model base sebelum subtest assembly terkuantisasi: puncak
	// memori assembly satu model F32 0.5B sudah beberapa GB; menahan dua
	// model sekaligus mengundang tekanan memori pada host kualifikasi.
	if err := baseModel.Close(); err != nil {
		t.Fatalf("close base model: %v", err)
	}

	cases := []struct {
		name string
		dir  string
	}{
		{"GPTQ", filepath.Join(root, "gptq")},
		{"AWQ", filepath.Join(root, "awq")},
		{"EXL2", filepath.Join(root, "exl2")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model, report, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), tc.dir, t41AssemblyOptions())
			if err != nil {
				t.Fatalf("assemble %s quantized model: %v", tc.name, err)
			}
			defer model.Close()
			if report.LoadedKeys == 0 {
				t.Fatalf("%s report LoadedKeys = 0", tc.name)
			}
			logits := forwardDecoderOnly(t, model, prompt)
			for i := range logits {
				if math.IsNaN(float64(logits[i])) || math.IsInf(float64(logits[i]), 0) {
					t.Fatalf("%s forward non-finite logit at %d", tc.name, i)
				}
			}
			argmax, top := t41LastArgmax(logits, len(prompt), basePlan.VocabularySize)
			corr := t41LogitCorrelation(logits, baseLogits, len(prompt), basePlan.VocabularySize)
			t.Logf("%s assembly: loadedKeys=%d argmax=%d (base %d) topLogit=%.4f (base %.4f) lastPosCorr=%.6f", tc.name, report.LoadedKeys, argmax, baseArgmax, top, baseTop, corr)
			if argmax != baseArgmax {
				t.Fatalf("%s argmax %d != base argmax %d", tc.name, argmax, baseArgmax)
			}
			// Ambang 0.95: tafsir packing/semantik yang salah berkorelasi
			// dekat 0 pada logit; kuantisasi 4-bit model 0.5B yang benar
			// terukur 0.97+ pada sesi T41.4 (GPTQ 0.971, AWQ 0.974).
			if corr < 0.95 {
				t.Fatalf("%s last-position logit correlation %.6f < 0.95", tc.name, corr)
			}
		})
	}
}

func t41AssemblyOptions() ModelBuildOptions {
	loadLimits := DefaultSafetensorsLoadLimits()
	loadLimits.MaxShardFileBytes = 2 << 30
	loadLimits.MaxTotalBytes = 8 << 30
	loadLimits.MaxElements = 1 << 40
	loadLimits.MaxTensors = 8192
	fileLimits := DefaultSafetensorsLimits()
	fileLimits.MaxFileBytes = 2 << 30
	fileLimits.MaxElements = 1 << 40
	fileLimits.MaxTensors = 8192
	return ModelBuildOptions{LoadLimits: loadLimits, FileLimits: fileLimits}
}

func t41LastArgmax(logits []float32, positions, vocab int) (int, float32) {
	start := (positions - 1) * vocab
	bestID, bestValue := 0, float32(math.Inf(-1))
	for i := 0; i < vocab; i++ {
		if value := logits[start+i]; value > bestValue {
			bestID, bestValue = i, value
		}
	}
	return bestID, bestValue
}

func t41LogitCorrelation(a, b []float32, positions, vocab int) float64 {
	start := (positions - 1) * vocab
	var sa, sb, saa, sbb, sab float64
	n := float64(vocab)
	for i := 0; i < vocab; i++ {
		x, y := float64(a[start+i]), float64(b[start+i])
		sa += x
		sb += y
		saa += x * x
		sbb += y * y
		sab += x * y
	}
	cov := sab/n - (sa/n)*(sb/n)
	vx := saa/n - (sa/n)*(sa/n)
	vy := sbb/n - (sb/n)*(sb/n)
	if vx <= 0 || vy <= 0 {
		return 0
	}
	return cov / math.Sqrt(vx*vy)
}
