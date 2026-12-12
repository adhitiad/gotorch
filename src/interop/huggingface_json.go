package interop

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

func isHuggingFaceNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}

func validateHuggingFaceFinite(value float64, field string) error {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return fmt.Errorf("%w: Hugging Face %s must be finite", errs.ErrInvalidArgument, field)
	}
	return nil
}

func validateHuggingFaceString(value string, limits HuggingFaceLimits, field string) error {
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: Hugging Face %s is not valid UTF-8", errs.ErrInvalidSerialization, field)
	}
	if len(value) > limits.MaxStringBytes {
		return &ResourceLimitError{
			Limit: "huggingface_string_bytes", Actual: int64(len(value)), Allowed: int64(limits.MaxStringBytes),
		}
	}
	for _, r := range value {
		if r < 0x20 {
			return fmt.Errorf("%w: Hugging Face %s contains a control character", errs.ErrInvalidSerialization, field)
		}
	}
	return nil
}

func validateHuggingFaceJSONValue(raw json.RawMessage, limits HuggingFaceLimits, depth int) error {
	if depth > limits.MaxDepth {
		return &ResourceLimitError{Limit: "huggingface_depth", Actual: int64(depth), Allowed: int64(limits.MaxDepth)}
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	return walkHuggingFaceJSON(decoder, limits, depth)
}

func walkHuggingFaceJSON(decoder *json.Decoder, limits HuggingFaceLimits, depth int) error {
	if depth > limits.MaxDepth {
		return &ResourceLimitError{Limit: "huggingface_depth", Actual: int64(depth), Allowed: int64(limits.MaxDepth)}
	}
	token, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("%w: malformed Hugging Face JSON value: %v", errs.ErrInvalidSerialization, err)
	}
	switch value := token.(type) {
	case json.Delim:
		switch value {
		case '{':
			fields := 0
			seen := make(map[string]struct{})
			for decoder.More() {
				keyToken, err := decoder.Token()
				if err != nil {
					return fmt.Errorf("%w: malformed Hugging Face JSON key: %v", errs.ErrInvalidSerialization, err)
				}
				key, ok := keyToken.(string)
				if !ok {
					return fmt.Errorf("%w: Hugging Face JSON key is not a string", errs.ErrInvalidSerialization)
				}
				if err := validateHuggingFaceString(key, limits, "JSON key"); err != nil {
					return err
				}
				if _, duplicate := seen[key]; duplicate {
					return fmt.Errorf("%w: duplicate Hugging Face JSON key %q", errs.ErrInvalidSerialization, key)
				}
				seen[key] = struct{}{}
				fields++
				if fields > limits.MaxObjectFields {
					return resourceCountLimit("huggingface_object_fields", fields, limits.MaxObjectFields)
				}
				if err := walkHuggingFaceJSON(decoder, limits, depth+1); err != nil {
					return err
				}
			}
			closing, err := decoder.Token()
			if err != nil || closing != json.Delim('}') {
				return fmt.Errorf("%w: Hugging Face JSON object is not closed", errs.ErrInvalidSerialization)
			}
		case '[':
			items := 0
			for decoder.More() {
				items++
				if items > limits.MaxArrayItems {
					return resourceCountLimit("huggingface_array_items", items, limits.MaxArrayItems)
				}
				if err := walkHuggingFaceJSON(decoder, limits, depth+1); err != nil {
					return err
				}
			}
			closing, err := decoder.Token()
			if err != nil || closing != json.Delim(']') {
				return fmt.Errorf("%w: Hugging Face JSON array is not closed", errs.ErrInvalidSerialization)
			}
		default:
			return fmt.Errorf("%w: unexpected Hugging Face JSON delimiter %q", errs.ErrInvalidSerialization, value)
		}
	case string:
		return validateHuggingFaceString(value, limits, "string value")
	case json.Number:
		if len(value) > limits.MaxStringBytes {
			return &ResourceLimitError{
				Limit: "huggingface_string_bytes", Actual: int64(len(value)), Allowed: int64(limits.MaxStringBytes),
			}
		}
	case bool, nil:
	default:
		return fmt.Errorf("%w: unexpected Hugging Face JSON token %T", errs.ErrInvalidSerialization, token)
	}
	return nil
}

func decodeHuggingFaceObject(data []byte, limits HuggingFaceLimits, allowed map[string]struct{}, assign func(string, json.RawMessage) error) error {
	if !utf8.Valid(data) {
		return fmt.Errorf("%w: Hugging Face metadata is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return fmt.Errorf("%w: Hugging Face metadata must be a JSON object", errs.ErrInvalidSerialization)
	}
	seen := make(map[string]struct{})
	fields := 0
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return fmt.Errorf("%w: malformed Hugging Face metadata key: %v", errs.ErrInvalidSerialization, err)
		}
		key, ok := keyToken.(string)
		if !ok {
			return fmt.Errorf("%w: Hugging Face metadata key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateHuggingFaceString(key, limits, "metadata key"); err != nil {
			return err
		}
		if _, duplicate := seen[key]; duplicate {
			return fmt.Errorf("%w: duplicate Hugging Face metadata field %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}
		fields++
		if fields > limits.MaxObjectFields {
			return resourceCountLimit("huggingface_object_fields", fields, limits.MaxObjectFields)
		}
		if _, ok := allowed[key]; !ok {
			return fmt.Errorf("%w: unsupported Hugging Face field %q", errs.ErrUnsupportedOperation, key)
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return fmt.Errorf("%w: malformed Hugging Face field %q", errs.ErrInvalidSerialization, key)
		}
		if err := validateHuggingFaceJSONValue(raw, limits, 1); err != nil {
			return fmt.Errorf("hugging face field %q: %w", key, err)
		}
		if err := assign(key, raw); err != nil {
			return fmt.Errorf("hugging face field %q: %w", key, err)
		}
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim('}') {
		return fmt.Errorf("%w: Hugging Face metadata object is not closed", errs.ErrInvalidSerialization)
	}
	return requireJSONEOF(decoder)
}

func decodeHuggingFaceString(raw json.RawMessage, field string, limits HuggingFaceLimits) (string, error) {
	if isHuggingFaceNull(raw) {
		return "", fmt.Errorf("%w: Hugging Face %s must be a string", errs.ErrInvalidSerialization, field)
	}
	var value string
	decoder := json.NewDecoder(bytes.NewReader(raw))
	if err := decoder.Decode(&value); err != nil {
		return "", fmt.Errorf("%w: Hugging Face %s must be a string", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return "", err
	}
	if err := validateHuggingFaceString(value, limits, field); err != nil {
		return "", err
	}
	return value, nil
}

// requireHuggingFaceNumberToken menolak token JSON non-angka (mis. string
// "4") yang sebaliknya akan diterima decoder json.Number karena tipe
// json.Number adalah string. Field bertipe angka wajib berupa token angka.
func requireHuggingFaceNumberToken(raw json.RawMessage, field string) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || (trimmed[0] != '-' && (trimmed[0] < '0' || trimmed[0] > '9')) {
		return fmt.Errorf("%w: Hugging Face %s must be a number", errs.ErrInvalidSerialization, field)
	}
	return nil
}

func decodeHuggingFaceInt64(raw json.RawMessage, field string) (int64, error) {
	if isHuggingFaceNull(raw) {
		return 0, fmt.Errorf("%w: Hugging Face %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	if err := requireHuggingFaceNumberToken(raw, field); err != nil {
		return 0, err
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var number json.Number
	if err := decoder.Decode(&number); err != nil {
		return 0, fmt.Errorf("%w: Hugging Face %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	value, err := number.Int64()
	if err != nil {
		return 0, fmt.Errorf("%w: Hugging Face %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return 0, err
	}
	return value, nil
}

func decodeHuggingFaceFloat64(raw json.RawMessage, field string) (float64, error) {
	if isHuggingFaceNull(raw) {
		return 0, fmt.Errorf("%w: Hugging Face %s must be a number", errs.ErrInvalidSerialization, field)
	}
	if err := requireHuggingFaceNumberToken(raw, field); err != nil {
		return 0, err
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var number json.Number
	if err := decoder.Decode(&number); err != nil {
		return 0, fmt.Errorf("%w: Hugging Face %s must be a number", errs.ErrInvalidSerialization, field)
	}
	value, err := number.Float64()
	if err != nil {
		return 0, fmt.Errorf("%w: Hugging Face %s must be a number", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return 0, err
	}
	if err := validateHuggingFaceFinite(value, field); err != nil {
		return 0, err
	}
	return value, nil
}

func decodeHuggingFaceBool(raw json.RawMessage, field string) (bool, error) {
	if isHuggingFaceNull(raw) {
		return false, fmt.Errorf("%w: Hugging Face %s must be a boolean", errs.ErrInvalidSerialization, field)
	}
	var value bool
	decoder := json.NewDecoder(bytes.NewReader(raw))
	if err := decoder.Decode(&value); err != nil {
		return false, fmt.Errorf("%w: Hugging Face %s must be a boolean", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return false, err
	}
	return value, nil
}

func decodeHuggingFaceStringArray(raw json.RawMessage, field string, limits HuggingFaceLimits) ([]string, error) {
	if isHuggingFaceNull(raw) {
		return nil, nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('[') {
		return nil, fmt.Errorf("%w: Hugging Face %s must be an array", errs.ErrInvalidSerialization, field)
	}
	result := make([]string, 0)
	for decoder.More() {
		if len(result) >= limits.MaxArrayItems {
			return nil, resourceCountLimit("huggingface_array_items", len(result)+1, limits.MaxArrayItems)
		}
		item, err := decodeHuggingFaceString(readHuggingFaceRaw(decoder), field+" item", limits)
		if err != nil {
			return nil, err
		}
		result = append(result, item)
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim(']') {
		return nil, fmt.Errorf("%w: Hugging Face %s array is not closed", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, err
	}
	return result, nil
}

func decodeHuggingFaceInt64Array(raw json.RawMessage, field string, limits HuggingFaceLimits) ([]int64, error) {
	if isHuggingFaceNull(raw) {
		return nil, nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('[') {
		return nil, fmt.Errorf("%w: Hugging Face %s must be an array", errs.ErrInvalidSerialization, field)
	}
	result := make([]int64, 0)
	for decoder.More() {
		if len(result) >= limits.MaxArrayItems {
			return nil, resourceCountLimit("huggingface_array_items", len(result)+1, limits.MaxArrayItems)
		}
		item, err := decodeHuggingFaceInt64(readHuggingFaceRaw(decoder), field+" item")
		if err != nil {
			return nil, err
		}
		result = append(result, item)
	}
	closing, err := decoder.Token()
	if err != nil || closing != json.Delim(']') {
		return nil, fmt.Errorf("%w: Hugging Face %s array is not closed", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, err
	}
	return result, nil
}

func decodeHuggingFaceTokenIDs(raw json.RawMessage, field string, limits HuggingFaceLimits) ([]int64, error) {
	if isHuggingFaceNull(raw) {
		return nil, nil
	}
	trimmed := bytes.TrimSpace(raw)
	var values []int64
	if len(trimmed) > 0 && trimmed[0] == '[' {
		var err error
		values, err = decodeHuggingFaceInt64Array(raw, field, limits)
		if err != nil {
			return nil, err
		}
	} else {
		value, err := decodeHuggingFaceInt64(raw, field)
		if err != nil {
			return nil, err
		}
		values = []int64{value}
	}
	for _, value := range values {
		if value < 0 || value > limits.MaxTokenID {
			return nil, &ResourceLimitError{
				Limit: "huggingface_token_id", Actual: value, Allowed: limits.MaxTokenID,
			}
		}
	}
	return values, nil
}

func readHuggingFaceRaw(decoder *json.Decoder) json.RawMessage {
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil {
		return nil
	}
	return raw
}
