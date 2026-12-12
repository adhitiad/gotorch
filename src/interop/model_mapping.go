package interop

import (
	"strconv"
	"strings"
)

// Pemetaan nama bobot checkpoint keluarga decoder-only Hugging Face
// (llama/mistral/qwen2 berbagi tata letak ini) ke nama logis kanonik
// model GoTorch (lihat transformer.DecoderOnlyModel.ParameterNameMap).
// Prefix "model." pada nama sumber bersifat opsional: checkpoint hasil
// `save_pretrained` untuk LlamaForCausalLM memuatnya, ekspor terstrip
// tidak.
//
// Tata letak blok yang dipetakan adalah pre-norm: input_layernorm adalah
// norm1 (sebelum attention), post_attention_layernorm adalah norm2
// (sebelum MLP), sesuai CausalDecoderBlock.

// MapDecoderOnlyKey memetakan satu nama bobot sumber HF ke nama logis
// GoTorch. ok=false berarti nama di luar tata letak yang didukung.
func MapDecoderOnlyKey(source string) (string, bool) {
	name := strings.TrimPrefix(source, "model.")
	switch name {
	case "embed_tokens.weight":
		return "embedding.weight", true
	case "norm.weight":
		return "final_norm.weight", true
	case "lm_head.weight":
		return "lm_head.weight", true
	}
	if !strings.HasPrefix(name, "layers.") {
		return "", false
	}
	rest := name[len("layers."):]
	dot := strings.Index(rest, ".")
	if dot < 0 {
		return "", false
	}
	index, err := strconv.Atoi(rest[:dot])
	if err != nil || index < 0 {
		return "", false
	}
	tail := rest[dot+1:]
	prefix := "layers." + strconv.Itoa(index)
	switch tail {
	case "self_attn.q_proj.weight":
		return prefix + ".attention.query.weight", true
	case "self_attn.k_proj.weight":
		return prefix + ".attention.key.weight", true
	case "self_attn.v_proj.weight":
		return prefix + ".attention.value.weight", true
	case "self_attn.o_proj.weight":
		return prefix + ".attention.output.weight", true
	case "self_attn.q_proj.bias":
		return prefix + ".attention.query.bias", true
	case "self_attn.k_proj.bias":
		return prefix + ".attention.key.bias", true
	case "self_attn.v_proj.bias":
		return prefix + ".attention.value.bias", true
	case "input_layernorm.weight":
		return prefix + ".norm1.weight", true
	case "post_attention_layernorm.weight":
		return prefix + ".norm2.weight", true
	case "mlp.gate_proj.weight":
		return prefix + ".feed_forward.gate.weight", true
	case "mlp.up_proj.weight":
		return prefix + ".feed_forward.up.weight", true
	case "mlp.down_proj.weight":
		return prefix + ".feed_forward.down.weight", true
	}
	return "", false
}

// HFKeyForLogical adalah kebalikan MapDecoderOnlyKey untuk nama logis
// model GoTorch: menghasilkan nama sumber HF kanonis (dengan prefix
// "model." kecuali lm_head).
func HFKeyForLogical(logical string) (string, bool) {
	switch logical {
	case "embedding.weight":
		return "model.embed_tokens.weight", true
	case "final_norm.weight":
		return "model.norm.weight", true
	case "lm_head.weight":
		return "lm_head.weight", true
	}
	if !strings.HasPrefix(logical, "layers.") {
		return "", false
	}
	rest := logical[len("layers."):]
	dot := strings.Index(rest, ".")
	if dot < 0 {
		return "", false
	}
	index, err := strconv.Atoi(rest[:dot])
	if err != nil || index < 0 {
		return "", false
	}
	tail := rest[dot+1:]
	prefix := "model.layers." + strconv.Itoa(index)
	switch tail {
	case "attention.query.weight":
		return prefix + ".self_attn.q_proj.weight", true
	case "attention.key.weight":
		return prefix + ".self_attn.k_proj.weight", true
	case "attention.value.weight":
		return prefix + ".self_attn.v_proj.weight", true
	case "attention.output.weight":
		return prefix + ".self_attn.o_proj.weight", true
	case "attention.query.bias":
		return prefix + ".self_attn.q_proj.bias", true
	case "attention.key.bias":
		return prefix + ".self_attn.k_proj.bias", true
	case "attention.value.bias":
		return prefix + ".self_attn.v_proj.bias", true
	case "norm1.weight", "norm1.gamma":
		return prefix + ".input_layernorm.weight", true
	case "norm2.weight", "norm2.gamma":
		return prefix + ".post_attention_layernorm.weight", true
	case "feed_forward.gate.weight":
		return prefix + ".mlp.gate_proj.weight", true
	case "feed_forward.up.weight":
		return prefix + ".mlp.up_proj.weight", true
	case "feed_forward.down.weight":
		return prefix + ".mlp.down_proj.weight", true
	}
	return "", false
}

// decoderOnlyWeightMapper adalah SafetensorsWeightMapper dari nama sumber
// HF ke nama parameter aktual model terkontruksi.
type decoderOnlyWeightMapper struct {
	logicalToActual map[string]string
}

// NewDecoderOnlyWeightMapper membuat mapper untuk model yang sudah
// terkontruksi dari ParameterNameMap-nya.
func NewDecoderOnlyWeightMapper(parameterNameMap map[string]string) SafetensorsWeightMapper {
	return decoderOnlyWeightMapper{logicalToActual: parameterNameMap}
}

// Map memetakan satu nama bobot sumber.
func (m decoderOnlyWeightMapper) Map(source string) (string, bool) {
	logical, ok := MapDecoderOnlyKey(source)
	if !ok {
		return "", false
	}
	actual, ok := m.logicalToActual[logical]
	return actual, ok
}
