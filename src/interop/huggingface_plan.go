package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
)

// HuggingFacePlan adalah pemetaan config dan metadata generation yang sudah
// divalidasi ke identifier arsitektur serta nilai primitive GoTorch. Plan ini
// tidak membangun modul, memuat bobot atau mengeksekusi model.
type HuggingFacePlan struct {
	Architecture          HuggingFaceArchitecture
	DType                 dtype.DType
	VocabularySize        int
	ModelDim              int
	HiddenDim             int
	QueryHeads            int
	KeyValueHeads         int
	HeadDim               int
	Layers                int
	MaxPositionEmbeddings int
	RoPETheta             float64
	BOS                   []int64
	EOS                   []int64
	PAD                   []int64
	// TieWordEmbeddings adalah nilai tie_word_embeddings config bila
	// dinyatakan eksplisit (HasTieWordEmbeddings).
	TieWordEmbeddings    bool
	HasTieWordEmbeddings bool
	DoSample             bool
	SamplingConfig       generation.SamplingConfig
	MaxLength            int
	MaxNewTokens         int
	NumReturnSequences   int
	// AttentionBias kini terwujud di builder (proyeksi q/k/v berbias,
	// mis. Qwen2). MLPBias/RopeInterleaved masih ditolak resolusi plan
	// secara eksplisit (lihat validateHuggingFacePlanConfig).
	// Field-field berikut ditambahkan di akhir struct demi kompatibilitas
	// literal posisional pemakai lama.
	AttentionBias   bool
	MLPBias         bool
	RopeInterleaved bool
	// HasAttentionBias menyatakan attention_bias dinyatakan eksplisit
	// di config (false berarti absen). Ditambahkan di akhir struct demi
	// kompatibilitas literal posisional; membedakan "absen" (qwen2
	// terpin: bobot berbias diterima) dari "eksplisit false".
	HasAttentionBias bool
}

// ResolveHuggingFacePlan memetakan config.json dan generation_config.json yang
// telah divalidasi ke HuggingFacePlan. Metadata generation boleh nil.
func ResolveHuggingFacePlan(config *HuggingFaceConfig, metadata *HuggingFaceGenerationMetadata) (*HuggingFacePlan, error) {
	architecture, err := validateHuggingFacePlanConfig(config)
	if err != nil {
		return nil, err
	}
	if err := validateHuggingFacePlanMetadata(metadata); err != nil {
		return nil, err
	}

	heads, err := huggingFacePlatformInt(config.NumAttentionHeads, "num_attention_heads")
	if err != nil {
		return nil, err
	}
	keyValueHeads, err := huggingFacePlatformInt(config.NumKeyValueHeads, "num_key_value_heads")
	if err != nil {
		return nil, err
	}
	modelDim, err := huggingFacePlatformInt(config.HiddenSize, "hidden_size")
	if err != nil {
		return nil, err
	}
	hiddenDim, err := huggingFacePlatformInt(config.IntermediateSize, "intermediate_size")
	if err != nil {
		return nil, err
	}
	vocabularySize, err := huggingFacePlatformInt(config.VocabSize, "vocab_size")
	if err != nil {
		return nil, err
	}
	layers, err := huggingFacePlatformInt(config.NumHiddenLayers, "num_hidden_layers")
	if err != nil {
		return nil, err
	}
	maxPosition, err := huggingFacePlatformInt(config.MaxPositionEmbeddings, "max_position_embeddings")
	if err != nil {
		return nil, err
	}

	plan := &HuggingFacePlan{
		Architecture:          architecture,
		DType:                 config.GoTorchDType,
		VocabularySize:        vocabularySize,
		ModelDim:              modelDim,
		HiddenDim:             hiddenDim,
		QueryHeads:            heads,
		KeyValueHeads:         keyValueHeads,
		HeadDim:               modelDim / heads,
		Layers:                layers,
		MaxPositionEmbeddings: maxPosition,
		RoPETheta:             config.RoPETheta,
		BOS:                   append([]int64(nil), config.BOS...),
		EOS:                   append([]int64(nil), config.EOS...),
		PAD:                   append([]int64(nil), config.PAD...),
		TieWordEmbeddings:     config.TieWordEmbeddings,
		HasTieWordEmbeddings:  config.HasTieWordEmbeddings,
		AttentionBias:         config.AttentionBias,
		HasAttentionBias:      config.HasAttentionBias,
		MLPBias:               config.MLPBias,
		RopeInterleaved:       config.RopeInterleaved,
		DoSample:              false,
		SamplingConfig:        generation.DefaultSamplingConfig(),
		NumReturnSequences:    1,
	}
	if plan.RoPETheta == 0 {
		plan.RoPETheta = huggingFaceDefaultRoPETheta
	}
	if metadata != nil {
		if len(metadata.BOS) > 0 {
			plan.BOS = append([]int64(nil), metadata.BOS...)
		}
		if len(metadata.EOS) > 0 {
			plan.EOS = append([]int64(nil), metadata.EOS...)
		}
		if len(metadata.PAD) > 0 {
			plan.PAD = append([]int64(nil), metadata.PAD...)
		}
		plan.DoSample = metadata.HasDoSample && metadata.DoSample
		if metadata.HasTemperature {
			plan.SamplingConfig.Temperature = metadata.Temperature
		}
		if metadata.HasTopK {
			topK, err := huggingFacePlatformInt(metadata.TopK, "top_k")
			if err != nil {
				return nil, err
			}
			plan.SamplingConfig.TopK = topK
		}
		if metadata.HasTopP {
			plan.SamplingConfig.TopP = metadata.TopP
		}
		if metadata.HasRepetitionPenalty {
			plan.SamplingConfig.RepetitionPenalty = metadata.RepetitionPenalty
		}
		if metadata.HasMaxLength {
			value, err := huggingFacePlatformInt(metadata.MaxLength, "max_length")
			if err != nil {
				return nil, err
			}
			plan.MaxLength = value
		}
		if metadata.HasMaxNewTokens {
			value, err := huggingFacePlatformInt(metadata.MaxNewTokens, "max_new_tokens")
			if err != nil {
				return nil, err
			}
			plan.MaxNewTokens = value
		}
		if metadata.HasNumReturnSequences {
			plan.NumReturnSequences = int(metadata.NumReturnSequences)
		}
	}
	if err := plan.SamplingConfig.Validate(); err != nil {
		return nil, fmt.Errorf("hugging face sampling config: %w", err)
	}
	return plan, nil
}

// Clone mengembalikan salinan plan sehingga pemanggil tidak dapat mengubah
// slice token yang dipakai stop condition.
func (p *HuggingFacePlan) Clone() *HuggingFacePlan {
	if p == nil {
		return nil
	}
	copyValue := *p
	copyValue.Architecture = cloneHuggingFaceArchitecture(p.Architecture)
	copyValue.BOS = append([]int64(nil), p.BOS...)
	copyValue.EOS = append([]int64(nil), p.EOS...)
	copyValue.PAD = append([]int64(nil), p.PAD...)
	return &copyValue
}

// StopCondition membangun stop condition generasi dari EOS dan max_new_tokens.
// max_length tidak dipakai karena panjang prompt tidak diketahui plan ini.
func (p *HuggingFacePlan) StopCondition() generation.StopCondition {
	if p == nil {
		return func(int64, string, []int64) bool { return false }
	}
	conditions := make([]generation.StopCondition, 0, 2)
	if len(p.EOS) > 0 {
		conditions = append(conditions, generation.StopOnToken(p.EOS...))
	}
	if p.MaxNewTokens > 0 {
		conditions = append(conditions, generation.StopOnMaxTokens(p.MaxNewTokens))
	}
	if len(conditions) == 0 {
		return func(int64, string, []int64) bool { return false }
	}
	return generation.CompositeStopCondition(conditions...)
}

func huggingFacePlatformInt(value int64, field string) (int, error) {
	if value < 0 || value > maxHuggingFacePlatformInt {
		return 0, &ResourceLimitError{
			Limit: "huggingface_" + field, Actual: value, Allowed: maxHuggingFacePlatformInt,
		}
	}
	return int(value), nil
}

func validateHuggingFacePlanConfig(config *HuggingFaceConfig) (HuggingFaceArchitecture, error) {
	if config == nil {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face config is nil", errs.ErrInvalidArgument)
	}
	architecture, err := validateHuggingFaceClasses(config.ModelType, config.Architectures, config.GoTorchDType)
	if err != nil {
		return HuggingFaceArchitecture{}, err
	}
	if err := ValidateDType(FormatHuggingFace, config.TorchDType); err != nil {
		return HuggingFaceArchitecture{}, err
	}
	mapping, ok := LookupDType(FormatHuggingFace, config.TorchDType)
	if !ok || mapping.DType != config.GoTorchDType {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face config dtype mismatch", errs.ErrUnsupportedDType)
	}
	values := []struct {
		name  string
		value int64
	}{
		{"vocab_size", config.VocabSize}, {"hidden_size", config.HiddenSize},
		{"intermediate_size", config.IntermediateSize}, {"num_hidden_layers", config.NumHiddenLayers},
		{"num_attention_heads", config.NumAttentionHeads}, {"num_key_value_heads", config.NumKeyValueHeads},
		{"max_position_embeddings", config.MaxPositionEmbeddings},
	}
	for _, item := range values {
		if item.value <= 0 {
			return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face config %s must be positive", errs.ErrInvalidArgument, item.name)
		}
	}
	if config.NumKeyValueHeads > config.NumAttentionHeads || config.NumAttentionHeads%config.NumKeyValueHeads != 0 {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face num_key_value_heads must divide num_attention_heads", errs.ErrInvalidArgument)
	}
	if config.HiddenSize%config.NumAttentionHeads != 0 {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face hidden_size must be divisible by num_attention_heads", errs.ErrInvalidArgument)
	}
	if err := validateHuggingFaceFinite(config.RoPETheta, "rope_theta"); err != nil {
		return HuggingFaceArchitecture{}, err
	}
	if config.RoPETheta < 0 {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face rope_theta must be non-negative", errs.ErrInvalidArgument)
	}
	if config.MLPBias {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face mlp_bias=true is not implemented by the decoder builder", errs.ErrUnsupportedOperation)
	}
	if config.RopeInterleaved && architecture.Position == HuggingFacePositionRoPE {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face rope_interleaved=true is not implemented", errs.ErrUnsupportedOperation)
	}
	return architecture, nil
}

func validateHuggingFacePlanMetadata(metadata *HuggingFaceGenerationMetadata) error {
	if metadata == nil {
		return nil
	}
	for _, ids := range [][]int64{metadata.BOS, metadata.EOS, metadata.PAD} {
		for _, id := range ids {
			if id < 0 {
				return fmt.Errorf("%w: Hugging Face token id must be non-negative", errs.ErrInvalidArgument)
			}
		}
	}
	if metadata.HasMaxLength && metadata.MaxLength <= 0 {
		return fmt.Errorf("%w: Hugging Face max_length must be positive", errs.ErrInvalidArgument)
	}
	if metadata.HasMaxNewTokens && metadata.MaxNewTokens <= 0 {
		return fmt.Errorf("%w: Hugging Face max_new_tokens must be positive", errs.ErrInvalidArgument)
	}
	if metadata.HasTopK && metadata.TopK < 0 {
		return fmt.Errorf("%w: Hugging Face top_k must be non-negative", errs.ErrInvalidArgument)
	}
	for _, item := range []struct {
		name  string
		value float64
	}{
		{"temperature", metadata.Temperature}, {"top_p", metadata.TopP},
		{"repetition_penalty", metadata.RepetitionPenalty},
	} {
		if err := validateHuggingFaceFinite(item.value, item.name); err != nil {
			return err
		}
	}
	if metadata.HasTemperature && metadata.Temperature < 0 {
		return fmt.Errorf("%w: Hugging Face temperature must be non-negative", errs.ErrInvalidArgument)
	}
	if metadata.HasTopP && (metadata.TopP < 0 || metadata.TopP > 1) {
		return fmt.Errorf("%w: Hugging Face top_p must be in [0,1]", errs.ErrInvalidArgument)
	}
	if metadata.HasRepetitionPenalty && metadata.RepetitionPenalty <= 0 {
		return fmt.Errorf("%w: Hugging Face repetition_penalty must be positive", errs.ErrInvalidArgument)
	}
	if metadata.HasNumReturnSequences && metadata.NumReturnSequences != 1 {
		return fmt.Errorf("%w: Hugging Face num_return_sequences > 1", errs.ErrUnsupportedOperation)
	}
	return nil
}
