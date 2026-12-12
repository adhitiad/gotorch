package interop

import (
	"path/filepath"
	"strings"
	"testing"
)

// TestPinnedAWQFixtureQualification adalah gerbang T41.2 untuk fixture AWQ
// terpin (audit T41.0 §3): verifikasi SHA-256, sensus tensor, dekuantisasi
// seluruh 168 Linear dengan metadata hasil ekstraksi config (packing
// gemm), dan paritas bobot terhadap model dasar BF16 terpin.
func TestPinnedAWQFixtureQualification(t *testing.T) {
	root := t41PinnedPath(t, "")
	dir := filepath.Join(root, "awq")
	path := filepath.Join(dir, t41AWQFile)
	t41PinnedSHA256(t, path, t41AWQSHA256)

	parsedConfig := t41ConfigQuantization(t, dir)
	if parsedConfig.AWQ == nil {
		t.Fatalf("pinned AWQ config parsed as %+v, want AWQ", parsedConfig)
	}
	meta := *parsedConfig.AWQ
	if meta.Bits != 4 || meta.GroupSize != 128 || meta.Packing != "gemm" || !meta.ZeroPoint {
		t.Fatalf("pinned AWQ config metadata = %+v, want bits4 group128 gemm zero_point=true", meta)
	}

	tensors, _ := t41LoadTensors(t, path)
	for _, suffix := range []string{".qweight", ".qzeros", ".scales"} {
		if got := t41CountSuffix(tensors, suffix); got != 168 {
			t.Fatalf("AWQ census suffix %s count = %d, want 168", suffix, got)
		}
	}
	if got := t41CountSuffix(tensors, ".g_idx"); got != 0 {
		t.Fatalf("AWQ census g_idx count = %d, want 0", got)
	}

	base := t41RequireBase(t, root)
	parityPrefixes := map[string]string{
		"model.layers.0.self_attn.q_proj": "model.layers.0.input_layernorm.weight",
		"model.layers.23.mlp.gate_proj":   "model.layers.23.post_attention_layernorm.weight",
	}
	decoded := 0
	for name := range tensors {
		if !strings.HasSuffix(name, ".qweight") {
			continue
		}
		prefix := strings.TrimSuffix(name, ".qweight")
		dense, err := DecodeAWQLinearWeightWithMetadata(tensors, prefix, meta)
		if err != nil {
			t.Fatalf("DecodeAWQLinearWeightWithMetadata %s: %v", prefix, err)
		}
		if normName, ok := parityPrefixes[prefix]; ok {
			// down_proj tidak dibandingkan ke base di sini: channel
			// scaling-nya hidup di jalur gate/up, bukan di satu norm,
			// sehingga referensi mentah tidak valid untuknya. Ia tetap
			// terdekode penuh di loop ini.
			t41FoldedParityVsBase(t, base, tensors, dense, prefix+".weight", normName)
		}
		if err := dense.Close(); err != nil {
			t.Fatalf("close dequantized %s: %v", prefix, err)
		}
		decoded++
	}
	if decoded != 168 {
		t.Fatalf("AWQ dequantized linears = %d, want 168", decoded)
	}
}
