package interop

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// TestBuildQuantizedDecoderOnlyModelSyntheticGPTQ adalah uji assembly
// selalu-jalan T41.4: checkpoint GPTQ kecil (qwen2, bias q/k/v hadir,
// lm_head tied) dirakit lewat entry terkuantisasi, parameter hasil
// dekuantisasi dibandingkan terhadap nilai yang dihitung independen dari
// kode terpaket, dan forward deterministik-finite.
func TestBuildQuantizedDecoderOnlyModelSyntheticGPTQ(t *testing.T) {
	const (
		vocab        = 256
		hidden       = 64
		intermediate = 128
		layers       = 2
		heads        = 4
		kvHeads      = 2
	)
	dir := t.TempDir()
	configJSON := `{
		"model_type": "qwen2",
		"architectures": ["Qwen2ForCausalLM"],
		"torch_dtype": "float32",
		"hidden_act": "silu",
		"vocab_size": 256,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"max_position_embeddings": 512,
		"rms_norm_eps": 0.000001,
		"tie_word_embeddings": true,
		"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 16, "desc_act": false, "sym": true}
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(configJSON), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}

	entries := []SafetensorsWriteEntry{}
	add := func(name string, value *tensor.Tensor) {
		entries = append(entries, SafetensorsWriteEntry{Name: name, Tensor: value})
	}
	defer func() {
		for _, entry := range entries {
			_ = entry.Tensor.Close()
		}
	}()
	seq := func(n int, seed int32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(((int32(i)*7+seed)%13)-6) * 0.01
		}
		return out
	}
	add("model.embed_tokens.weight", mustTensor(t, seq(vocab*hidden, 1), vocab, hidden))
	add("model.norm.weight", mustTensor(t, seq(hidden, 2), hidden))

	code := func(row, col int) int { return 8 + ((row + col) % 3) - 1 }
	packedWord := func(codes []int) int32 {
		var word uint32
		for lane, c := range codes {
			word |= uint32(c&0xF) << (4 * uint(lane))
		}
		return int32(word)
	}
	addQuantized := func(prefix string, inDim, outDim int) {
		const pf = 8 // bits=4
		const groupSize = 16
		groups := inDim / groupSize
		qweight := make([]int32, 0, (inDim/pf)*outDim)
		for packedRow := 0; packedRow < inDim/pf; packedRow++ {
			for col := 0; col < outDim; col++ {
				codes := make([]int, pf)
				for lane := 0; lane < pf; lane++ {
					codes[lane] = code(packedRow*pf+lane, col)
				}
				qweight = append(qweight, packedWord(codes))
			}
		}
		add(prefix+".qweight", mustTensor(t, qweight, int64(inDim/pf), int64(outDim)))
		// qzeros output-packed: semua lane 7 (midpoint simetris tersimpan).
		mid := packedWord([]int{7, 7, 7, 7, 7, 7, 7, 7})
		qzeros := make([]int32, groups*(outDim/pf))
		for i := range qzeros {
			qzeros[i] = mid
		}
		add(prefix+".qzeros", mustTensor(t, qzeros, int64(groups), int64(outDim/pf)))
		scales := make([]float32, groups*outDim)
		for i := range scales {
			scales[i] = 0.1
		}
		add(prefix+".scales", mustTensor(t, scales, int64(groups), int64(outDim)))
		gidx := make([]int32, inDim)
		for row := range gidx {
			gidx[row] = int32(row / groupSize)
		}
		add(prefix+".g_idx", mustTensor(t, gidx, int64(inDim)))
	}

	for layer := 0; layer < layers; layer++ {
		base := "model.layers." + itoa(layer)
		add(base+".input_layernorm.weight", mustTensor(t, seq(hidden, 3), hidden))
		add(base+".post_attention_layernorm.weight", mustTensor(t, seq(hidden, 4), hidden))
		addQuantized(base+".self_attn.q_proj", hidden, hidden)
		addQuantized(base+".self_attn.k_proj", hidden, kvHeads*16)
		addQuantized(base+".self_attn.v_proj", hidden, kvHeads*16)
		addQuantized(base+".self_attn.o_proj", hidden, hidden)
		addQuantized(base+".mlp.gate_proj", hidden, intermediate)
		addQuantized(base+".mlp.up_proj", hidden, intermediate)
		addQuantized(base+".mlp.down_proj", intermediate, hidden)
		// Bias q/k/v hadir pada checkpoint qwen2 (tidak ada di config).
		add(base+".self_attn.q_proj.bias", mustTensor(t, seq(hidden, 5), hidden))
		add(base+".self_attn.k_proj.bias", mustTensor(t, seq(kvHeads*16, 6), kvHeads*16))
		add(base+".self_attn.v_proj.bias", mustTensor(t, seq(kvHeads*16, 7), kvHeads*16))
	}

	if err := WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}

	model, report, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoadQuantizedDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	if !report.TiedWeights {
		t.Fatalf("report tied = false, want true (lm_head absent + tie_word_embeddings)")
	}

	// Parameter query layer0 harus sama dengan dekuantisasi independen:
	// w[col][row] = (code(row,col)-8) * 0.1 pada logika [out][in].
	nameMap := model.ParameterNameMap()
	actual, ok := nameMap["layers.0.attention.query.weight"]
	if !ok {
		t.Fatalf("query weight logical name missing in ParameterNameMap %v", nameMap)
	}
	if _, biased := nameMap["layers.0.attention.query.bias"]; !biased {
		t.Fatalf("query bias logical name missing; bias wiring broken: %v", nameMap)
	}
	found := false
	for _, named := range model.Parameters() {
		if named.Name != actual {
			continue
		}
		found = true
		snapshot, err := named.Parameter.Snapshot()
		if err != nil {
			t.Fatalf("snapshot query: %v", err)
		}
		values, err := tensor.Read[float32](snapshot)
		_ = snapshot.Close()
		if err != nil {
			t.Fatalf("read query snapshot: %v", err)
		}
		for col := 0; col < hidden; col++ {
			for row := 0; row < hidden; row++ {
				want := float32(code(row, col)-8) * 0.1
				if got := values[col*hidden+row]; got != want {
					t.Fatalf("query weight [%d][%d] = %v, want %v", col, row, got, want)
				}
			}
		}
	}
	if !found {
		t.Fatalf("query parameter %q not found in model parameters", actual)
	}

	logits1 := forwardDecoderOnly(t, model, []int64{1, 42, 250})
	logits2 := forwardDecoderOnly(t, model, []int64{1, 42, 250})
	if len(logits1) != 3*vocab {
		t.Fatalf("logits length = %d, want %d", len(logits1), 3*vocab)
	}
	for i := range logits1 {
		if logits1[i] != logits2[i] {
			t.Fatalf("forward not deterministic at %d: %v vs %v", i, logits1[i], logits2[i])
		}
		if math.IsNaN(float64(logits1[i])) || math.IsInf(float64(logits1[i]), 0) {
			t.Fatalf("forward non-finite logit at %d: %v", i, logits1[i])
		}
	}
}

// TestBuildQuantizedRejectsInvalidCheckpointLayouts adalah regresi
// keamanan T41.5 untuk entry assembly: direktori yang bukan checkpoint
// terkuantisasi tunggal yang sah harus ditolak sebelum model apa pun
// dibangun atau diterbitkan.
func TestBuildQuantizedRejectsInvalidCheckpointLayouts(t *testing.T) {
	baseConfig := `{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"torch_dtype":"float32","hidden_act":"silu","vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":512,"rms_norm_eps":0.000001,"tie_word_embeddings":true`
	writeDir := func(t *testing.T, quant string, files ...string) string {
		t.Helper()
		dir := t.TempDir()
		body := baseConfig
		if quant != "" {
			body += `,"quantization_config":` + quant
		}
		body += `}`
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(body), 0o644); err != nil {
			t.Fatalf("write config: %v", err)
		}
		for _, name := range files {
			if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
				t.Fatalf("write %s: %v", name, err)
			}
		}
		return dir
	}
	const gptqQuant = `{"quant_method":"gptq","bits":4,"group_size":16,"desc_act":false,"sym":true}`

	t.Run("dense config without quantization_config", func(t *testing.T) {
		dir := writeDir(t, "", "model.safetensors")
		_, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "declares no quantization_config") {
			t.Fatalf("error = %v, want declares-no-quantization_config", err)
		}
	})
	t.Run("ambiguous weights files", func(t *testing.T) {
		dir := writeDir(t, gptqQuant, "model.safetensors", "output.safetensors")
		_, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "ambiguous") {
			t.Fatalf("error = %v, want ambiguous weights", err)
		}
	})
	t.Run("sharded quantized checkpoint unsupported", func(t *testing.T) {
		dir := writeDir(t, gptqQuant, "model.safetensors", "safetensors.index.json")
		_, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "sharded quantized") {
			t.Fatalf("error = %v, want sharded unsupported", err)
		}
	})
	t.Run("missing weights file", func(t *testing.T) {
		dir := writeDir(t, gptqQuant)
		_, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "no single-file quantized weights") {
			t.Fatalf("error = %v, want no single-file weights", err)
		}
	})
	t.Run("unknown quantization method", func(t *testing.T) {
		dir := writeDir(t, `{"quant_method":"gguf"}`, "model.safetensors")
		_, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
		if err == nil || !strings.Contains(err.Error(), "unsupported") {
			t.Fatalf("error = %v, want unsupported method", err)
		}
	})
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	digits := []byte{}
	for v > 0 {
		digits = append([]byte{byte('0' + v%10)}, digits...)
		v /= 10
	}
	return string(digits)
}
