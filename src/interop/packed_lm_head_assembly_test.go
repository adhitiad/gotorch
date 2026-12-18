package interop

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// writeSyntheticGPTQCheckpoint menulis checkpoint GPTQ sintetis (qwen2) dengan
// lm_head terkuantisasi. tied=true berarti tie_word_embeddings dan lm_head
// tidak ditulis (dipakai untuk kasus penolakan).
func writeSyntheticGPTQCheckpoint(t testing.TB, dir string, tied bool, vocab int) {
	t.Helper()
	const (
		hidden       = 32
		intermediate = 64
		layers       = 1
		heads        = 2
		kvHeads      = 1
	)
	tieValue := "false"
	if tied {
		tieValue = "true"
	}
	config := `{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"torch_dtype":"float32","hidden_act":"silu","vocab_size":` + itoa(vocab) +
		`,"hidden_size":` + itoa(hidden) + `,"intermediate_size":` + itoa(intermediate) + `,"num_hidden_layers":` + itoa(layers) +
		`,"num_attention_heads":` + itoa(heads) + `,"num_key_value_heads":` + itoa(kvHeads) + `,"max_position_embeddings":64,"rms_norm_eps":0.000001,"tie_word_embeddings":` + tieValue +
		`,"quantization_config":{"quant_method":"gptq","bits":4,"group_size":16,"desc_act":false,"sym":true}}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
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
	add("model.embed_tokens.weight", mustTensor(t, seq(vocab*hidden, 1), int64(vocab), hidden))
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
		const pf = 8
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
	}
	if !tied {
		addQuantized("lm_head", hidden, vocab)
	}
	if err := WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
}

// BenchmarkPackedLMHeadModelLevel mengukur level model (bukan pinned): forward
// penuh pada checkpoint GPTQ sintetis dengan LM head dense vs packed.
// Melaporkan ns/op, B/op, allocs/op; checkpoint terpin tetap dibutuhkan untuk
// verdict G2.
func BenchmarkPackedLMHeadModelLevel(b *testing.B) {
	// Sensitivitas ukuran head: vocab kecil vs lebih besar. Bila keunggulan
	// packed hilang saat head membesar, hasil vocab kecil tidak boleh
	// digeneralisasi.
	for _, vocab := range []int{32, 512} {
		dir := b.TempDir()
		writeSyntheticGPTQCheckpoint(b, dir, false, vocab)
		tokens := []int64{1, 7, 13}
		for _, packed := range []bool{false, true} {
			name := "dense-lm-head"
			if packed {
				name = "packed-lm-head"
			}
			b.Run(fmt.Sprintf("vocab=%d/%s", vocab, name), func(b *testing.B) {
				model, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{PackedQuantizedWeights: packed})
				if err != nil {
					b.Fatal(err)
				}
				defer model.Close()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_ = forwardDecoderOnly(b, model, tokens)
				}
			})
		}
	}
}

// TestBuildQuantizedPackedLMHeadParity: dengan opt-in, LM head memakai modul
// packed dan logits sama dengan jalur dense; tanpa opt-in perilaku lama tetap.
func TestBuildQuantizedPackedLMHeadParity(t *testing.T) {
	dir := t.TempDir()
	writeSyntheticGPTQCheckpoint(t, dir, false, 32)
	tokens := []int64{1, 7, 13}

	denseModel, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("dense build: %v", err)
	}
	defer denseModel.Close()
	denseLogits := forwardDecoderOnly(t, denseModel, tokens)

	packedModel, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{PackedQuantizedWeights: true})
	if err != nil {
		t.Fatalf("packed build: %v", err)
	}
	defer packedModel.Close()
	packedLogits := forwardDecoderOnly(t, packedModel, tokens)
	if len(packedLogits) != len(denseLogits) {
		t.Fatalf("packed logits %d, dense %d", len(packedLogits), len(denseLogits))
	}
	for i := range denseLogits {
		diff := math.Abs(float64(packedLogits[i]) - float64(denseLogits[i]))
		limit := 1e-5 * math.Max(1, math.Abs(float64(denseLogits[i])))
		if diff > limit {
			t.Fatalf("logit %d packed=%v dense=%v diff=%g", i, packedLogits[i], denseLogits[i], diff)
		}
	}
}

// TestBuildQuantizedPackedLMHeadRejectsTied: head tied tidak punya proyektor
// terpisah, jadi opt-in ditolak eksplisit (bukan diam-diam diabaikan).
func TestBuildQuantizedPackedLMHeadRejectsTied(t *testing.T) {
	dir := t.TempDir()
	writeSyntheticGPTQCheckpoint(t, dir, true, 32)
	model, _, err := BuildAndLoadQuantizedDecoderOnlyModel(context.Background(), dir, ModelBuildOptions{PackedQuantizedWeights: true})
	if model != nil {
		_ = model.Close()
		t.Fatal("tied packed build must not publish a model")
	}
	if err == nil {
		t.Fatal("tied packed build should be rejected")
	}
}
