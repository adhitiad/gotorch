package interop

import (
	"path/filepath"
	"strings"
	"testing"
)

// outFeatures arsitektur terpin per sufiks Linear (sensus T41.3 terhadap
// config qwen2: hidden 896, intermediate 4864, KV heads 2×64, vocab 151936).
var t41EXL2OutBySuffix = map[string]int64{
	".q_proj":    896,
	".k_proj":    128,
	".v_proj":    128,
	".o_proj":    896,
	".gate_proj": 4864,
	".up_proj":   4864,
	".down_proj": 896,
}

// TestPinnedEXL2FixtureQualification adalah gerbang T41.3 untuk fixture EXL2
// terpin (audit T41.0 §3): verifikasi SHA-256, sensus tensor, penurunan
// GroupSizes dari q_groups setiap Linear (termasuk lm_head head_bits),
// dekuantisasi seluruh 169 Linear, dan paritas bobot terhadap model dasar
// BF16 terpin pada Linear perwakilan.
func TestPinnedEXL2FixtureQualification(t *testing.T) {
	root := t41PinnedPath(t, "")
	dir := filepath.Join(root, "exl2")
	path := filepath.Join(dir, t41EXL2File)
	t41PinnedSHA256(t, path, t41EXL2SHA256)

	parsedConfig := t41ConfigQuantization(t, dir)
	if parsedConfig.EXL2 == nil {
		t.Fatalf("pinned EXL2 config parsed as %+v, want EXL2", parsedConfig)
	}
	if parsedConfig.EXL2.Version != "0.2.4" || parsedConfig.EXL2.Bits != 4 || parsedConfig.EXL2.HeadBits != 6 {
		t.Fatalf("pinned EXL2 checkpoint config = %+v, want version 0.2.4 bits 4 head_bits 6", *parsedConfig.EXL2)
	}

	tensors, _ := t41LoadTensors(t, path)
	for _, suffix := range []string{".q_weight", ".q_scale", ".q_scale_max", ".q_groups", ".q_invperm"} {
		if got := t41CountSuffix(tensors, suffix); got != 169 {
			t.Fatalf("EXL2 census suffix %s count = %d, want 169", suffix, got)
		}
	}

	base := t41RequireBase(t, root)
	parityPrefixes := map[string]bool{
		"model.layers.0.self_attn.q_proj": true,
		"model.layers.0.mlp.down_proj":    true,
		"model.layers.23.mlp.gate_proj":   true,
		"lm_head":                         true,
	}
	decoded := 0
	for name := range tensors {
		if !strings.HasSuffix(name, ".q_weight") {
			continue
		}
		prefix := strings.TrimSuffix(name, ".q_weight")
		outFeatures, ok := t41EXL2OutFeatures(prefix)
		if !ok {
			t.Fatalf("no pinned outFeatures expectation for EXL2 prefix %q", prefix)
		}
		meta, err := DeriveEXL2LinearMetadata(tensors, prefix, outFeatures)
		if err != nil {
			t.Fatalf("DeriveEXL2LinearMetadata %s: %v", prefix, err)
		}
		dense, err := DecodeEXL2LinearWeightWithMetadata(tensors, prefix, meta)
		if err != nil {
			t.Fatalf("DecodeEXL2LinearWeightWithMetadata %s: %v", prefix, err)
		}
		if parityPrefixes[prefix] {
			baseName := prefix + ".weight"
			if prefix == "lm_head" {
				// Base Qwen2.5 tied: tidak ada lm_head.weight terpisah;
				// head berbagi tensor embed_tokens yang sama.
				baseName = "model.embed_tokens.weight"
			}
			t41ParityVsBase(t, base, dense, baseName)
		}
		if err := dense.Close(); err != nil {
			t.Fatalf("close dequantized %s: %v", prefix, err)
		}
		decoded++
	}
	if decoded != 169 {
		t.Fatalf("EXL2 dequantized linears = %d, want 169", decoded)
	}
}

func t41EXL2OutFeatures(prefix string) (int64, bool) {
	if prefix == "lm_head" {
		return 151936, true
	}
	for suffix, out := range t41EXL2OutBySuffix {
		if strings.HasSuffix(prefix, suffix) {
			return out, true
		}
	}
	return 0, false
}
