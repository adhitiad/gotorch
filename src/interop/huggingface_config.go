package interop

import (
	"encoding/json"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

var huggingFaceConfigFields = fieldSet(
	"_name_or_path", "architectures", "bos_token_id", "eos_token_id", "hidden_act",
	"hidden_size", "intermediate_size", "layer_norm_eps", "model_type",
	"num_attention_heads", "num_hidden_layers", "num_key_value_heads", "pad_token_id",
	"rms_norm_eps", "rope_theta", "tie_word_embeddings", "torch_dtype",
	"torchscript", "transformers_version", "use_cache", "vocab_size",
	"max_position_embeddings",
	// Field kebijakan T32.1: bias dan varian RoPE adalah semantik dan
	// divalidasi; sisanya adalah metadata yang terbukti tidak mengubah
	// graph decoder yang diinstansiasi dan diterima secara eksplisit.
	"attention_bias", "attention_dropout", "initializer_range", "is_llama_config",
	"mlp_bias", "pretraining_tp", "rope_interleaved", "rope_scaling",
	"transformers.js_config",
	// Field config qwen2 terkuantisasi (T41.4): quantization_config
	// divalidasi bentuknya di sini dan ditafsirkan builder terkuantisasi
	// terpisah; sliding-window divalidasi dan hanya diterima bila
	// use_sliding_window=false (semantik window tidak diimplementasikan).
	"quantization_config", "max_window_layers", "sliding_window", "use_sliding_window",
)

func fieldSet(names ...string) map[string]struct{} {
	result := make(map[string]struct{}, len(names))
	for _, name := range names {
		result[name] = struct{}{}
	}
	return result
}

// ReadHuggingFaceConfigFile membaca config.json dengan batas eksplisit.
func ReadHuggingFaceConfigFile(path string, limits HuggingFaceLimits) (*HuggingFaceConfig, error) {
	data, err := readHuggingFaceFile(path, limits)
	if err != nil {
		return nil, err
	}
	return ParseHuggingFaceConfig(data, limits)
}

// ParseHuggingFaceConfig mengurai dan memvalidasi config.json Hugging Face lalu
// memetakannya ke arsitektur GoTorch yang terdaftar.
func ParseHuggingFaceConfig(data []byte, limits HuggingFaceLimits) (*HuggingFaceConfig, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "huggingface_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	values := &huggingFaceConfigValues{}
	if err := decodeHuggingFaceObject(data, limits, huggingFaceConfigFields, func(key string, raw json.RawMessage) error {
		return values.assign(key, raw, limits)
	}); err != nil {
		return nil, err
	}
	return values.finish(limits)
}

type huggingFaceConfigValues struct {
	modelType            string
	architectures        []string
	torchDType           string
	vocabSize            int64
	hiddenSize           int64
	intermediateSize     int64
	layers               int64
	heads                int64
	kvHeads              int64
	hasKVHeads           bool
	maxPosition          int64
	ropeTheta            float64
	hiddenAct            string
	layerNormEps         float64
	rmsNormEps           float64
	bos                  []int64
	eos                  []int64
	pad                  []int64
	tieWordEmbeddings    bool
	hasTieWordEmbeddings bool
	attentionBias        bool
	hasAttentionBias     bool
	mlpBias              bool
	hasMLPBias           bool
	attentionDropout     float64
	ropeInterleaved      bool
	seen                 map[string]struct{}
}

func (v *huggingFaceConfigValues) assign(key string, raw json.RawMessage, limits HuggingFaceLimits) error {
	if v.seen == nil {
		v.seen = make(map[string]struct{})
	}
	v.seen[key] = struct{}{}
	var err error
	switch key {
	case "model_type":
		v.modelType, err = decodeHuggingFaceString(raw, key, limits)
	case "architectures":
		v.architectures, err = decodeHuggingFaceStringArray(raw, key, limits)
	case "torch_dtype":
		v.torchDType, err = decodeHuggingFaceString(raw, key, limits)
	case "vocab_size":
		v.vocabSize, err = decodeHuggingFaceInt64(raw, key)
	case "hidden_size":
		v.hiddenSize, err = decodeHuggingFaceInt64(raw, key)
	case "intermediate_size":
		v.intermediateSize, err = decodeHuggingFaceInt64(raw, key)
	case "num_hidden_layers":
		v.layers, err = decodeHuggingFaceInt64(raw, key)
	case "num_attention_heads":
		v.heads, err = decodeHuggingFaceInt64(raw, key)
	case "num_key_value_heads":
		v.kvHeads, err = decodeHuggingFaceInt64(raw, key)
		v.hasKVHeads = err == nil
	case "max_position_embeddings":
		v.maxPosition, err = decodeHuggingFaceInt64(raw, key)
	case "rope_theta":
		v.ropeTheta, err = decodeHuggingFaceFloat64(raw, key)
	case "hidden_act":
		v.hiddenAct, err = decodeHuggingFaceString(raw, key, limits)
	case "layer_norm_eps", "rms_norm_eps":
		var value float64
		value, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && value <= 0 {
			err = fmt.Errorf("%w: Hugging Face %s must be positive", errs.ErrInvalidArgument, key)
		}
		if err == nil && key == "layer_norm_eps" {
			v.layerNormEps = value
		} else if err == nil {
			v.rmsNormEps = value
		}
	case "bos_token_id", "eos_token_id", "pad_token_id":
		var values []int64
		values, err = decodeHuggingFaceTokenIDs(raw, key, limits)
		switch key {
		case "bos_token_id":
			v.bos = values
		case "eos_token_id":
			v.eos = values
		case "pad_token_id":
			v.pad = values
		}
	case "tie_word_embeddings":
		var value bool
		value, err = decodeHuggingFaceBool(raw, key)
		if err == nil {
			v.tieWordEmbeddings = value
			v.hasTieWordEmbeddings = true
		}
	case "attention_bias", "mlp_bias", "rope_interleaved", "is_llama_config":
		var value bool
		value, err = decodeHuggingFaceBool(raw, key)
		if err == nil {
			switch key {
			case "attention_bias":
				v.attentionBias = value
				v.hasAttentionBias = true
			case "mlp_bias":
				v.mlpBias = value
				v.hasMLPBias = true
			case "rope_interleaved":
				v.ropeInterleaved = value
			}
		}
	case "attention_dropout":
		var value float64
		value, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && value < 0 {
			err = fmt.Errorf("%w: Hugging Face %s must not be negative", errs.ErrInvalidArgument, key)
		}
		if err == nil {
			v.attentionDropout = value
		}
	case "initializer_range":
		var value float64
		value, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && value <= 0 {
			err = fmt.Errorf("%w: Hugging Face %s must be positive", errs.ErrInvalidArgument, key)
		}
	case "pretraining_tp":
		var value int64
		value, err = decodeHuggingFaceInt64(raw, key)
		if err == nil && value <= 0 {
			err = fmt.Errorf("%w: Hugging Face %s must be positive", errs.ErrInvalidArgument, key)
		}
	case "rope_scaling":
		if !isHuggingFaceNull(raw) {
			err = fmt.Errorf("%w: Hugging Face rope_scaling must be null; scaled RoPE variants are not implemented", errs.ErrUnsupportedOperation)
		}
	case "transformers.js_config", "quantization_config":
		// Metadata produser: nilai JSON telah divalidasi bentuk dan
		// batasnya oleh decoder objek. quantization_config ditafsirkan
		// oleh jalur assembly terkuantisasi T41.4 dari byte config yang
		// sama; di parser dense ini ia tidak disimpan.
	case "sliding_window", "max_window_layers":
		var value int64
		value, err = decodeHuggingFaceInt64(raw, key)
		if err == nil && value <= 0 {
			err = fmt.Errorf("%w: Hugging Face %s must be positive", errs.ErrInvalidArgument, key)
		}
	case "use_sliding_window":
		var value bool
		value, err = decodeHuggingFaceBool(raw, key)
		if err == nil && value {
			err = fmt.Errorf("%w: Hugging Face use_sliding_window=true is not implemented", errs.ErrUnsupportedOperation)
		}
	case "torchscript", "use_cache":
		_, err = decodeHuggingFaceBool(raw, key)
	case "transformers_version", "_name_or_path":
		_, err = decodeHuggingFaceString(raw, key, limits)
	default:
		err = fmt.Errorf("%w: unsupported Hugging Face field %q", errs.ErrUnsupportedOperation, key)
	}
	return err
}

func (v *huggingFaceConfigValues) finish(limits HuggingFaceLimits) (*HuggingFaceConfig, error) {
	required := []struct {
		name  string
		value int64
	}{
		{"vocab_size", v.vocabSize}, {"hidden_size", v.hiddenSize},
		{"intermediate_size", v.intermediateSize}, {"num_hidden_layers", v.layers},
		{"num_attention_heads", v.heads}, {"max_position_embeddings", v.maxPosition},
	}
	for _, item := range required {
		if _, ok := v.seen[transformConfigFieldName(item.name)]; !ok {
			return nil, fmt.Errorf("%w: Hugging Face config is missing %s", errs.ErrInvalidSerialization, item.name)
		}
	}
	for _, name := range []string{"model_type", "torch_dtype", "hidden_act"} {
		if _, ok := v.seen[name]; !ok {
			return nil, fmt.Errorf("%w: Hugging Face config is missing %s", errs.ErrInvalidSerialization, name)
		}
	}
	if len(v.architectures) == 0 {
		return nil, fmt.Errorf("%w: Hugging Face config has no architectures", errs.ErrInvalidSerialization)
	}
	for _, item := range required {
		if item.value <= 0 || item.value > limits.MaxGenerationLength {
			return nil, &ResourceLimitError{
				Limit: "huggingface_" + item.name, Actual: item.value, Allowed: limits.MaxGenerationLength,
			}
		}
	}
	if v.vocabSize > limits.MaxTokenID {
		return nil, &ResourceLimitError{
			Limit: "huggingface_vocab_size", Actual: v.vocabSize, Allowed: limits.MaxTokenID,
		}
	}

	if err := ValidateDType(FormatHuggingFace, v.torchDType); err != nil {
		return nil, err
	}
	mapping, ok := LookupDType(FormatHuggingFace, v.torchDType)
	if !ok {
		return nil, fmt.Errorf("%w: Hugging Face dtype %q", errs.ErrUnsupportedDType, v.torchDType)
	}

	architecture, err := validateHuggingFaceClasses(v.modelType, v.architectures, mapping.DType)
	if err != nil {
		return nil, err
	}
	if err := validateHuggingFaceConfigShape(v, architecture); err != nil {
		return nil, err
	}

	kvHeads := v.kvHeads
	if !v.hasKVHeads {
		kvHeads = v.heads
	}
	ropeTheta := v.ropeTheta
	if ropeTheta == 0 {
		ropeTheta = huggingFaceDefaultRoPETheta
	}
	if ropeTheta <= 0 {
		return nil, fmt.Errorf("%w: Hugging Face rope_theta must be positive", errs.ErrInvalidArgument)
	}

	return &HuggingFaceConfig{
		ModelType:             v.modelType,
		Architectures:         append([]string(nil), v.architectures...),
		TorchDType:            v.torchDType,
		GoTorchDType:          mapping.DType,
		VocabSize:             v.vocabSize,
		HiddenSize:            v.hiddenSize,
		IntermediateSize:      v.intermediateSize,
		NumHiddenLayers:       v.layers,
		NumAttentionHeads:     v.heads,
		NumKeyValueHeads:      kvHeads,
		MaxPositionEmbeddings: v.maxPosition,
		RoPETheta:             ropeTheta,
		BOS:                   append([]int64(nil), v.bos...),
		EOS:                   append([]int64(nil), v.eos...),
		PAD:                   append([]int64(nil), v.pad...),
		TieWordEmbeddings:     v.tieWordEmbeddings,
		HasTieWordEmbeddings:  v.hasTieWordEmbeddings,
		AttentionBias:         v.attentionBias,
		HasAttentionBias:      v.hasAttentionBias,
		MLPBias:               v.mlpBias,
		HasMLPBias:            v.hasMLPBias,
		AttentionDropout:      v.attentionDropout,
		RopeInterleaved:       v.ropeInterleaved,
		Architecture:          architecture,
	}, nil
}

func transformConfigFieldName(name string) string { return name }

func validateHuggingFaceClasses(modelType string, classes []string, value dtype.DType) (HuggingFaceArchitecture, error) {
	var lastErr error
	for _, class := range classes {
		architecture, err := ValidateHuggingFaceArchitecture(modelType, class, value)
		if err != nil {
			lastErr = err
			continue
		}
		return architecture, nil
	}
	if lastErr != nil {
		return HuggingFaceArchitecture{}, lastErr
	}
	return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face class list for %q", errs.ErrUnsupportedOperation, modelType)
}

// huggingFaceActivation memetakan hidden_act ke keluarga feed-forward yang
// benar-benar diimplementasikan. "gelu" adalah erf exact, sedangkan
// "gelu_new"/"gelu_pytorch_tanh" adalah pendekatan tanh; keduanya tidak boleh
// dianggap setara karena hasil numeriknya berbeda.
func huggingFaceActivation(name string) (HuggingFaceFeedForward, error) {
	switch name {
	case "gelu":
		return HuggingFaceFeedForwardGELU, nil
	case "gelu_new", "gelu_pytorch_tanh":
		return HuggingFaceFeedForwardGELUTanh, nil
	case "silu", "swiglu":
		return HuggingFaceFeedForwardSwiGLU, nil
	default:
		return "", fmt.Errorf("%w: Hugging Face hidden_act %q", errs.ErrUnsupportedOperation, name)
	}
}

func validateHuggingFaceConfigShape(values *huggingFaceConfigValues, architecture HuggingFaceArchitecture) error {
	if values.kvHeads != 0 && (values.kvHeads > values.heads || values.heads%values.kvHeads != 0) {
		return fmt.Errorf("%w: Hugging Face num_key_value_heads must divide num_attention_heads", errs.ErrInvalidArgument)
	}
	if values.hiddenSize%values.heads != 0 {
		return fmt.Errorf("%w: Hugging Face hidden_size must be divisible by num_attention_heads", errs.ErrInvalidArgument)
	}
	activation, err := huggingFaceActivation(values.hiddenAct)
	if err != nil {
		return err
	}
	if activation != architecture.FeedForward {
		return fmt.Errorf("%w: Hugging Face hidden_act %q does not match %s feed-forward %q", errs.ErrUnsupportedOperation, values.hiddenAct, architecture.ModelType, architecture.FeedForward)
	}
	if architecture.Position == HuggingFacePositionRoPE && values.maxPosition <= 0 {
		return fmt.Errorf("%w: Hugging Face RoPE config requires max_position_embeddings", errs.ErrInvalidArgument)
	}
	if architecture.Position == HuggingFacePositionRoPE && values.ropeInterleaved {
		return fmt.Errorf("%w: Hugging Face rope_interleaved=true is not implemented", errs.ErrUnsupportedOperation)
	}
	if architecture.Norm == HuggingFaceNormRMS && values.rmsNormEps <= 0 {
		return fmt.Errorf("%w: Hugging Face RMSNorm config requires rms_norm_eps", errs.ErrInvalidArgument)
	}
	return nil
}
