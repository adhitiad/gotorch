package interop

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// HuggingFaceQuantizationConfig adalah hasil ekstraksi member
// quantization_config dari config.json checkpoint Hugging Face. Tepat satu
// dari GPTQ/AWQ/EXL2 terisi. EXL2 hanya terekspresi sebagai
// EXL2CheckpointConfig karena config EXL2 tidak memuat group sizes —
// detail per-grupnya hidup di tensor checkpoint (q_groups) dan baru utuh
// sebagai EXL2LinearMetadata setelah tensor-set checkpoint tersedia.
type HuggingFaceQuantizationConfig struct {
	QuantMethod string
	GPTQ        *GPTQLinearMetadata
	AWQ         *AWQLinearMetadata
	EXL2        *EXL2CheckpointConfig
}

// EXL2CheckpointConfig mencatat field level-config EXL2 yang terverifikasi
// dari producer (ExLlamaV2): versi alat dan bit nominal/head. Bits nominal
// harus bilangan bulat dalam himpunan subset decoder; bit-rerata pecahan
// (mis. bpw 4.5 pada repo lain) ditolak sebagai varian di luar subset.
type EXL2CheckpointConfig struct {
	Version  string
	Bits     int
	HeadBits int
}

// Validate memeriksa bahwa tepat satu format terisi dan isi format itu
// memenuhi kontraknya.
func (c *HuggingFaceQuantizationConfig) Validate() error {
	if c == nil {
		return fmt.Errorf("%w: Hugging Face quantization config is required", errs.ErrInvalidArgument)
	}
	count := 0
	if c.GPTQ != nil {
		count++
		if err := c.GPTQ.Validate(); err != nil {
			return err
		}
	}
	if c.AWQ != nil {
		count++
		if err := c.AWQ.Validate(); err != nil {
			return err
		}
	}
	if c.EXL2 != nil {
		count++
		if err := c.EXL2.Validate(); err != nil {
			return err
		}
	}
	if count != 1 {
		return fmt.Errorf("%w: Hugging Face quantization config must select exactly one format, got %d", errs.ErrInvalidArgument, count)
	}
	return nil
}

// Validate memeriksa field level-config EXL2.
func (c EXL2CheckpointConfig) Validate() error {
	switch c.Bits {
	case 2, 3, 4, 5, 6, 8:
	default:
		return fmt.Errorf("%w: EXL2 nominal bits %d is unsupported; only integral per-group subset bit widths are implemented", errs.ErrUnsupportedOperation, c.Bits)
	}
	if c.HeadBits != 0 {
		switch c.HeadBits {
		case 2, 3, 4, 5, 6, 8:
		default:
			return fmt.Errorf("%w: EXL2 head bits %d is unsupported", errs.ErrUnsupportedOperation, c.HeadBits)
		}
	}
	return nil
}

// huggingFaceQuantizationFields adalah gabungan field yang dikenali parser
// ekstraksi: field yang ditafsirkan ditangani per metode, field sisanya
// adalah field config producer yang terverifikasi dari fixture terpin
// T41.0 dan sengaja diabaikan (nilainya tetap divalidasi bentuk dan
// batasnya oleh decoder objek). Field di luar himpunan ini ditolak, sama
// seperti parser config utama.
var huggingFaceQuantizationFields = fieldSet(
	"quant_method", "bits", "group_size", "desc_act", "sym", "zero_point",
	"version", "head_bits",
	// Field GPTQ (AutoGPTQ) yang diabaikan: tidak mengubah tafsir packing.
	"batch_size", "block_name_to_quantize", "cache_block_outputs",
	"damp_percent", "dataset", "exllama_config", "max_input_length",
	"model_seqlen", "module_name_preceding_first_block",
	"modules_in_block_to_quantize", "pad_token_id", "tokenizer",
	"true_sequential", "use_cuda_fp16", "use_exllama",
	// Field AWQ (llm-awq) yang diabaikan.
	"modules_to_not_convert",
	// Field EXL2 (ExLlamaV2) yang diabaikan: catatan kalibrasi producer.
	"calibration",
)

// ParseHuggingFaceQuantizationConfig mengurai objek quantization_config
// (member config.json, bukan seluruh file) menjadi metadata T41.1 yang
// terverifikasi. Field penanda format lain ditolak sebagai varian yang
// tidak kompatibel; field yang ditafsirkan wajib bertipe tepat.
func ParseHuggingFaceQuantizationConfig(data []byte, limits HuggingFaceLimits) (*HuggingFaceQuantizationConfig, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "huggingface_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	raw := make(map[string]json.RawMessage)
	if err := decodeHuggingFaceObject(data, limits, huggingFaceQuantizationFields, func(key string, value json.RawMessage) error {
		raw[key] = append(json.RawMessage(nil), value...)
		return nil
	}); err != nil {
		return nil, err
	}
	methodRaw, ok := raw["quant_method"]
	if !ok {
		return nil, fmt.Errorf("%w: Hugging Face quantization_config is missing quant_method", errs.ErrInvalidSerialization)
	}
	method, err := decodeHuggingFaceString(methodRaw, "quant_method", limits)
	if err != nil {
		return nil, err
	}
	result := &HuggingFaceQuantizationConfig{QuantMethod: strings.ToLower(strings.TrimSpace(method))}
	switch result.QuantMethod {
	case "gptq":
		if err := rejectForeignQuantizationFields(raw, "zero_point", "head_bits", "calibration"); err != nil {
			return nil, err
		}
		bits, groupSize, err := quantizationBitsGroup(raw)
		if err != nil {
			return nil, err
		}
		descAct, err := optionalQuantizationBool(raw, "desc_act", false)
		if err != nil {
			return nil, err
		}
		symmetric, err := optionalQuantizationBool(raw, "sym", false)
		if err != nil {
			return nil, err
		}
		// Layout qzeros tidak dinyatakan config HF; default grup-packed
		// di sini dan dicocokkan terhadap tensor aktual pada validasi
		// tensor-set (fixture terpin T41.2 memakai varian output-packed).
		meta, err := NewGPTQLinearMetadata(bits, groupSize, symmetric, descAct, false)
		if err != nil {
			return nil, err
		}
		result.GPTQ = &meta
	case "awq":
		if err := rejectForeignQuantizationFields(raw, "desc_act", "sym", "head_bits", "calibration"); err != nil {
			return nil, err
		}
		bits, groupSize, err := quantizationBitsGroup(raw)
		if err != nil {
			return nil, err
		}
		if versionRaw, present := raw["version"]; present {
			version, err := decodeHuggingFaceString(versionRaw, "version", limits)
			if err != nil {
				return nil, err
			}
			if !strings.EqualFold(strings.TrimSpace(version), "gemm") {
				return nil, fmt.Errorf("%w: AWQ packing version %q is unsupported; only the GEMM packing subset is implemented", errs.ErrUnsupportedOperation, version)
			}
		}
		zeroPoint, err := optionalQuantizationBool(raw, "zero_point", true)
		if err != nil {
			return nil, err
		}
		meta, err := NewAWQLinearMetadata(bits, groupSize, zeroPoint)
		if err != nil {
			return nil, err
		}
		result.AWQ = &meta
	case "exl2":
		if err := rejectForeignQuantizationFields(raw, "group_size", "desc_act", "sym", "zero_point"); err != nil {
			return nil, err
		}
		bitsRaw, ok := raw["bits"]
		if !ok {
			return nil, fmt.Errorf("%w: Hugging Face EXL2 quantization_config is missing bits", errs.ErrInvalidSerialization)
		}
		bitsValue, err := decodeHuggingFaceFloat64(bitsRaw, "bits")
		if err != nil {
			return nil, err
		}
		if bitsValue != math.Trunc(bitsValue) {
			return nil, fmt.Errorf("%w: EXL2 nominal bits %v is fractional; only integral subset bit widths are implemented", errs.ErrUnsupportedOperation, bitsValue)
		}
		config := EXL2CheckpointConfig{Bits: int(bitsValue)}
		if versionRaw, present := raw["version"]; present {
			version, err := decodeHuggingFaceString(versionRaw, "version", limits)
			if err != nil {
				return nil, err
			}
			config.Version = version
		}
		if headRaw, present := raw["head_bits"]; present {
			headBits, err := decodeHuggingFaceInt64(headRaw, "head_bits")
			if err != nil {
				return nil, err
			}
			config.HeadBits = int(headBits)
		}
		if err := config.Validate(); err != nil {
			return nil, err
		}
		result.EXL2 = &config
	default:
		return nil, fmt.Errorf("%w: Hugging Face quantization method %q is unsupported; only gptq/awq/exl2 subsets are implemented", errs.ErrUnsupportedOperation, method)
	}
	if err := result.Validate(); err != nil {
		return nil, err
	}
	return result, nil
}

// HuggingFaceQuantizationConfigRaw mengekstrak member quantization_config
// dari seluruh byte config.json dengan batas yang sama seperti parser
// config utama. Nilai member lain hanya dilompati setelah bentuk dan
// batasnya divalidasi; nilai null berarti tidak ada konfigurasi
// kuantisasi. Duplikat member adalah error serialisasi.
func HuggingFaceQuantizationConfigRaw(data []byte, limits HuggingFaceLimits) (json.RawMessage, bool, error) {
	if err := limits.Validate(); err != nil {
		return nil, false, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, false, &ResourceLimitError{
			Limit: "huggingface_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	if !utf8.Valid(data) {
		return nil, false, fmt.Errorf("%w: Hugging Face metadata is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, false, fmt.Errorf("%w: Hugging Face metadata must be a JSON object", errs.ErrInvalidSerialization)
	}
	var result json.RawMessage
	found := false
	fields := 0
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nil, false, fmt.Errorf("%w: malformed Hugging Face metadata key: %v", errs.ErrInvalidSerialization, err)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, false, fmt.Errorf("%w: Hugging Face metadata key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateHuggingFaceString(key, limits, "metadata key"); err != nil {
			return nil, false, err
		}
		fields++
		if fields > limits.MaxObjectFields {
			return nil, false, resourceCountLimit("huggingface_object_fields", fields, limits.MaxObjectFields)
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return nil, false, fmt.Errorf("%w: malformed Hugging Face field %q", errs.ErrInvalidSerialization, key)
		}
		if err := validateHuggingFaceJSONValue(raw, limits, 1); err != nil {
			return nil, false, fmt.Errorf("hugging face field %q: %w", key, err)
		}
		if key != "quantization_config" {
			continue
		}
		if found {
			return nil, false, fmt.Errorf("%w: duplicate Hugging Face field %q", errs.ErrInvalidSerialization, key)
		}
		found = true
		if !isHuggingFaceNull(raw) {
			result = append(json.RawMessage(nil), raw...)
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return nil, false, fmt.Errorf("%w: Hugging Face metadata object is not closed", errs.ErrInvalidSerialization)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, false, err
	}
	return result, result != nil, nil
}

func quantizationBitsGroup(raw map[string]json.RawMessage) (int, int64, error) {
	bitsRaw, ok := raw["bits"]
	if !ok {
		return 0, 0, fmt.Errorf("%w: Hugging Face quantization_config is missing bits", errs.ErrInvalidSerialization)
	}
	bits, err := decodeHuggingFaceInt64(bitsRaw, "bits")
	if err != nil {
		return 0, 0, err
	}
	groupRaw, ok := raw["group_size"]
	if !ok {
		return 0, 0, fmt.Errorf("%w: Hugging Face quantization_config is missing group_size", errs.ErrInvalidSerialization)
	}
	groupSize, err := decodeHuggingFaceInt64(groupRaw, "group_size")
	if err != nil {
		return 0, 0, err
	}
	return int(bits), groupSize, nil
}

func optionalQuantizationBool(raw map[string]json.RawMessage, field string, fallback bool) (bool, error) {
	valueRaw, ok := raw[field]
	if !ok {
		return fallback, nil
	}
	return decodeHuggingFaceBool(valueRaw, field)
}

func rejectForeignQuantizationFields(raw map[string]json.RawMessage, foreign ...string) error {
	for _, field := range foreign {
		if _, present := raw[field]; present {
			return fmt.Errorf("%w: Hugging Face quantization_config field %q is incompatible with the declared quantization method", errs.ErrInvalidArgument, field)
		}
	}
	return nil
}
