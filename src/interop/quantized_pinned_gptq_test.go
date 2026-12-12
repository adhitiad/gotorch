package interop

import (
	"path/filepath"
	"strings"
	"testing"
)

// TestPinnedGPTQFixtureQualification adalah gerbang T41.2 untuk fixture
// GPTQ terpin (audit T41.0 §3): verifikasi SHA-256 byte terunduh, sensus
// tensor terhadap config terpin, dekuantisasi seluruh 168 Linear dengan
// metadata hasil ekstraksi config (ditambah varian qzeros output-packed
// yang ditentukan sensus), dan paritas bobot terhadap model dasar BF16
// terpin pada tiga Linear perwakilan.
func TestPinnedGPTQFixtureQualification(t *testing.T) {
	root := t41PinnedPath(t, "")
	dir := filepath.Join(root, "gptq")
	path := filepath.Join(dir, t41GPTQFile)
	t41PinnedSHA256(t, path, t41GPTQSHA256)

	parsedConfig := t41ConfigQuantization(t, dir)
	if parsedConfig.GPTQ == nil {
		t.Fatalf("pinned GPTQ config parsed as %+v, want GPTQ", parsedConfig)
	}
	configMeta := *parsedConfig.GPTQ
	if configMeta.Bits != 4 || configMeta.GroupSize != 128 || !configMeta.Symmetric || configMeta.DescAct {
		t.Fatalf("pinned GPTQ config metadata = %+v, want bits4 group128 sym=true desc_act=false", configMeta)
	}
	// Sensus T41.2: producer fixture menyimpan qzeros terpaket sepanjang
	// output dengan kode konstan midpoint, dan g_idx sekuensial. Metadata
	// binding karenanya memilih varian output-packed; bentuk sisanya
	// berasal dari config terpin.
	meta, err := NewGPTQLinearMetadata(configMeta.Bits, configMeta.GroupSize, configMeta.Symmetric, configMeta.DescAct, true)
	if err != nil {
		t.Fatalf("build binding GPTQ metadata: %v", err)
	}

	tensors, parsed := t41LoadTensors(t, path)
	for _, suffix := range []string{".qweight", ".qzeros", ".scales", ".g_idx"} {
		if got := t41CountSuffix(tensors, suffix); got != 168 {
			t.Fatalf("GPTQ census suffix %s count = %d, want 168", suffix, got)
		}
	}
	if _, ok := parsed.Metadata("model.layers.0.self_attn.q_proj.qzeros"); !ok {
		t.Fatalf("GPTQ census missing layer0 q_proj.qzeros")
	}

	base := t41RequireBase(t, root)
	parityPrefixes := map[string]bool{
		"model.layers.0.self_attn.q_proj": true,
		"model.layers.0.mlp.down_proj":    true,
		"model.layers.23.mlp.gate_proj":   true,
	}
	decoded := 0
	for name := range tensors {
		if !strings.HasSuffix(name, ".qweight") {
			continue
		}
		prefix := strings.TrimSuffix(name, ".qweight")
		dense, err := DecodeGPTQLinearWeightWithMetadata(tensors, prefix, meta)
		if err != nil {
			t.Fatalf("DecodeGPTQLinearWeightWithMetadata %s: %v", prefix, err)
		}
		if parityPrefixes[prefix] {
			t41ParityVsBase(t, base, dense, prefix+".weight")
		}
		if err := dense.Close(); err != nil {
			t.Fatalf("close dequantized %s: %v", prefix, err)
		}
		decoded++
	}
	if decoded != 168 {
		t.Fatalf("GPTQ dequantized linears = %d, want 168", decoded)
	}
}
