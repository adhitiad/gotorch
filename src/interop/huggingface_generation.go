package interop

import (
	"encoding/json"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

var huggingFaceGenerationFields = fieldSet(
	"_from_model_config", "bos_token_id", "do_sample", "eos_token_id",
	"max_length", "max_new_tokens", "num_return_sequences", "pad_token_id",
	"repetition_penalty", "temperature", "top_k", "top_p", "transformers_version",
)

// ReadHuggingFaceGenerationFile membaca generation_config.json dengan batas eksplisit.
func ReadHuggingFaceGenerationFile(path string, limits HuggingFaceLimits) (*HuggingFaceGenerationMetadata, error) {
	data, err := readHuggingFaceFile(path, limits)
	if err != nil {
		return nil, err
	}
	return ParseHuggingFaceGeneration(data, limits)
}

// ParseHuggingFaceGeneration mengurai dan memvalidasi metadata generation
// Hugging Face. Field di luar daftar tertutup ditolak, bukan diabaikan.
func ParseHuggingFaceGeneration(data []byte, limits HuggingFaceLimits) (*HuggingFaceGenerationMetadata, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "huggingface_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	values := &huggingFaceGenerationValues{seen: make(map[string]struct{})}
	if err := decodeHuggingFaceObject(data, limits, huggingFaceGenerationFields, func(key string, raw json.RawMessage) error {
		return values.assign(key, raw, limits)
	}); err != nil {
		return nil, err
	}
	return values.finish(), nil
}

type huggingFaceGenerationValues struct {
	bos                   []int64
	eos                   []int64
	pad                   []int64
	maxLength             int64
	maxNewTokens          int64
	doSample              bool
	temperature           float64
	topK                  int64
	topP                  float64
	repetitionPenalty     float64
	numReturnSequences    int64
	hasMaxLength          bool
	hasMaxNewTokens       bool
	hasDoSample           bool
	hasTemperature        bool
	hasTopK               bool
	hasTopP               bool
	hasRepetitionPenalty  bool
	hasNumReturnSequences bool
	seen                  map[string]struct{}
}

func (v *huggingFaceGenerationValues) assign(key string, raw json.RawMessage, limits HuggingFaceLimits) error {
	v.seen[key] = struct{}{}
	var err error
	switch key {
	case "bos_token_id", "eos_token_id", "pad_token_id":
		var ids []int64
		ids, err = decodeHuggingFaceTokenIDs(raw, key, limits)
		switch key {
		case "bos_token_id":
			v.bos = ids
		case "eos_token_id":
			v.eos = ids
		case "pad_token_id":
			v.pad = ids
		}
	case "max_length", "max_new_tokens":
		var value int64
		value, err = decodeHuggingFaceInt64(raw, key)
		if err == nil {
			err = validateHuggingFaceGenerationLength(value, key, limits)
		}
		if err == nil && key == "max_length" {
			v.maxLength, v.hasMaxLength = value, true
		} else if err == nil {
			v.maxNewTokens, v.hasMaxNewTokens = value, true
		}
	case "do_sample":
		v.doSample, err = decodeHuggingFaceBool(raw, key)
		v.hasDoSample = err == nil
	case "temperature":
		v.temperature, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && v.temperature < 0 {
			err = fmt.Errorf("%w: Hugging Face temperature must be non-negative", errs.ErrInvalidArgument)
		}
		v.hasTemperature = err == nil
	case "top_k":
		v.topK, err = decodeHuggingFaceInt64(raw, key)
		if err == nil && (v.topK < 0 || v.topK > limits.MaxGenerationLength) {
			err = &ResourceLimitError{Limit: "huggingface_top_k", Actual: v.topK, Allowed: limits.MaxGenerationLength}
		}
		v.hasTopK = err == nil
	case "top_p":
		v.topP, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && (v.topP < 0 || v.topP > 1) {
			err = fmt.Errorf("%w: Hugging Face top_p must be in [0,1]", errs.ErrInvalidArgument)
		}
		v.hasTopP = err == nil
	case "repetition_penalty":
		v.repetitionPenalty, err = decodeHuggingFaceFloat64(raw, key)
		if err == nil && v.repetitionPenalty <= 0 {
			err = fmt.Errorf("%w: Hugging Face repetition_penalty must be positive", errs.ErrInvalidArgument)
		}
		v.hasRepetitionPenalty = err == nil
	case "num_return_sequences":
		v.numReturnSequences, err = decodeHuggingFaceInt64(raw, key)
		if err == nil && v.numReturnSequences <= 0 {
			err = fmt.Errorf("%w: Hugging Face num_return_sequences must be positive", errs.ErrInvalidArgument)
		}
		if err == nil && v.numReturnSequences > 1 {
			err = fmt.Errorf("%w: Hugging Face num_return_sequences > 1", errs.ErrUnsupportedOperation)
		}
		v.hasNumReturnSequences = err == nil
	case "_from_model_config":
		_, err = decodeHuggingFaceBool(raw, key)
	case "transformers_version":
		_, err = decodeHuggingFaceString(raw, key, limits)
	default:
		err = fmt.Errorf("%w: unsupported Hugging Face generation field %q", errs.ErrUnsupportedOperation, key)
	}
	return err
}

func validateHuggingFaceGenerationLength(value int64, field string, limits HuggingFaceLimits) error {
	if value <= 0 || value > limits.MaxGenerationLength {
		return &ResourceLimitError{Limit: "huggingface_" + field, Actual: value, Allowed: limits.MaxGenerationLength}
	}
	return nil
}

func (v *huggingFaceGenerationValues) finish() *HuggingFaceGenerationMetadata {
	result := &HuggingFaceGenerationMetadata{
		BOS:                   append([]int64(nil), v.bos...),
		EOS:                   append([]int64(nil), v.eos...),
		PAD:                   append([]int64(nil), v.pad...),
		MaxLength:             v.maxLength,
		MaxNewTokens:          v.maxNewTokens,
		DoSample:              v.doSample,
		Temperature:           v.temperature,
		TopK:                  v.topK,
		TopP:                  v.topP,
		RepetitionPenalty:     v.repetitionPenalty,
		NumReturnSequences:    v.numReturnSequences,
		HasMaxLength:          v.hasMaxLength,
		HasMaxNewTokens:       v.hasMaxNewTokens,
		HasDoSample:           v.hasDoSample,
		HasTemperature:        v.hasTemperature,
		HasTopK:               v.hasTopK,
		HasTopP:               v.hasTopP,
		HasRepetitionPenalty:  v.hasRepetitionPenalty,
		HasNumReturnSequences: v.hasNumReturnSequences,
	}
	return result
}
