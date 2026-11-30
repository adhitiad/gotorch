package interop

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

func buildNativeHeader(kind NativeKind, payloadVersion uint32, payload []byte, metadata map[string]string, limits NativeLimits) ([]byte, error) {
	validated, err := validateNativeMetadata(metadata, limits)
	if err != nil {
		return nil, err
	}
	digest := sha256.Sum256(payload)
	header := nativeHeader{
		Kind:           string(kind),
		PayloadVersion: payloadVersion,
		PayloadBytes:   uint64(len(payload)),
		PayloadSHA256:  hex.EncodeToString(digest[:]),
		Metadata:       validated,
	}
	encoded, err := json.Marshal(header)
	if err != nil {
		return nil, fmt.Errorf("marshal native header: %w", err)
	}
	return encoded, nil
}

func decodeNativeHeader(header []byte, limits NativeLimits) (nativeHeader, error) {
	if !utf8.Valid(header) {
		return nativeHeader{}, fmt.Errorf("%w: native header is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(header))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nativeHeader{}, fmt.Errorf("%w: native header must be a JSON object", errs.ErrInvalidSerialization)
	}
	result := nativeHeader{}
	seen := make(map[string]struct{})
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nativeHeader{}, fmt.Errorf("%w: malformed native header key", errs.ErrInvalidSerialization)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nativeHeader{}, fmt.Errorf("%w: native header key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateNativeString(key, limits.MaxStringBytes, "native header key", false); err != nil {
			return nativeHeader{}, err
		}
		if _, duplicate := seen[key]; duplicate {
			return nativeHeader{}, fmt.Errorf("%w: duplicate native header key %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}

		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return nativeHeader{}, fmt.Errorf("%w: malformed native header field %q", errs.ErrInvalidSerialization, key)
		}
		if err := assignNativeHeaderField(&result, key, raw, limits); err != nil {
			return nativeHeader{}, err
		}
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nativeHeader{}, fmt.Errorf("%w: native header is not closed", errs.ErrInvalidSerialization)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nativeHeader{}, err
	}
	if result.Kind == "" || result.PayloadVersion == 0 || result.PayloadSHA256 == "" {
		return nativeHeader{}, fmt.Errorf("%w: native header is missing required fields", errs.ErrInvalidSerialization)
	}
	if err := NativeKind(result.Kind).Validate(); err != nil {
		return nativeHeader{}, err
	}
	return result, nil
}

func assignNativeHeaderField(result *nativeHeader, key string, raw json.RawMessage, limits NativeLimits) error {
	switch key {
	case "kind":
		if err := json.Unmarshal(raw, &result.Kind); err != nil {
			return fmt.Errorf("%w: invalid native kind", errs.ErrInvalidSerialization)
		}
		return nil
	case "payload_version":
		var value uint64
		if err := json.Unmarshal(raw, &value); err != nil {
			return fmt.Errorf("%w: invalid native payload_version", errs.ErrInvalidSerialization)
		}
		if value > uint64(^uint32(0)) {
			return fmt.Errorf("%w: native payload_version overflows uint32", errs.ErrInvalidSerialization)
		}
		result.PayloadVersion = uint32(value)
		return nil
	case "payload_bytes":
		if err := json.Unmarshal(raw, &result.PayloadBytes); err != nil {
			return fmt.Errorf("%w: invalid native payload_bytes", errs.ErrInvalidSerialization)
		}
		return nil
	case "payload_sha256":
		if err := json.Unmarshal(raw, &result.PayloadSHA256); err != nil {
			return fmt.Errorf("%w: invalid native payload_sha256", errs.ErrInvalidSerialization)
		}
		return nil
	case "metadata":
		metadata, err := decodeNativeMetadata(raw, limits)
		if err != nil {
			return err
		}
		result.Metadata = metadata
		return nil
	default:
		return fmt.Errorf("%w: unknown native header field %q", errs.ErrInvalidSerialization, key)
	}
}

func decodeNativeMetadata(raw json.RawMessage, limits NativeLimits) (map[string]string, error) {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, fmt.Errorf("%w: native metadata must be an object", errs.ErrInvalidSerialization)
	}
	result := make(map[string]string)
	seen := make(map[string]struct{})
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: malformed native metadata key", errs.ErrInvalidSerialization)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, fmt.Errorf("%w: native metadata key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateNativeString(key, limits.MaxStringBytes, "native metadata key", false); err != nil {
			return nil, err
		}
		if _, duplicate := seen[key]; duplicate {
			return nil, fmt.Errorf("%w: duplicate native metadata key %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}
		if len(seen) > limits.MaxMetadataEntries {
			return nil, &ResourceLimitError{
				Limit: "native_metadata_entries", Actual: int64(len(seen)), Allowed: int64(limits.MaxMetadataEntries),
			}
		}
		var value string
		if err := decoder.Decode(&value); err != nil {
			return nil, fmt.Errorf("%w: native metadata value %q is not a string", errs.ErrInvalidSerialization, key)
		}
		if err := validateNativeString(value, limits.MaxStringBytes, "native metadata value", true); err != nil {
			return nil, err
		}
		result[key] = value
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nil, fmt.Errorf("%w: native metadata is not closed", errs.ErrInvalidSerialization)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, err
	}
	return result, nil
}

func validateNativeMetadata(metadata map[string]string, limits NativeLimits) (map[string]string, error) {
	if len(metadata) > limits.MaxMetadataEntries {
		return nil, &ResourceLimitError{
			Limit: "native_metadata_entries", Actual: int64(len(metadata)), Allowed: int64(limits.MaxMetadataEntries),
		}
	}
	if len(metadata) == 0 {
		return nil, nil
	}
	result := make(map[string]string, len(metadata))
	for key, value := range metadata {
		if err := validateNativeString(key, limits.MaxStringBytes, "native metadata key", false); err != nil {
			return nil, err
		}
		if err := validateNativeString(value, limits.MaxStringBytes, "native metadata value", true); err != nil {
			return nil, err
		}
		result[key] = value
	}
	return result, nil
}

func validateNativeString(value string, limit int, field string, allowEmpty bool) error {
	if !allowEmpty && value == "" {
		return fmt.Errorf("%w: %s is empty", errs.ErrInvalidArgument, field)
	}
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: %s is not valid UTF-8", errs.ErrInvalidArgument, field)
	}
	if len(value) > limit {
		return &ResourceLimitError{
			Limit: "native_string_bytes", Actual: int64(len(value)), Allowed: int64(limit),
		}
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: %s contains a control character", errs.ErrInvalidArgument, field)
		}
	}
	return nil
}

func copyNativeMetadata(metadata map[string]string) map[string]string {
	if metadata == nil {
		return nil
	}
	result := make(map[string]string, len(metadata))
	for key, value := range metadata {
		result[key] = value
	}
	return result
}

func nativeTotalSize(headerLength, payloadLength int64) (int64, error) {
	prefix := int64(nativePrefixBytes)
	if headerLength < 0 || payloadLength < 0 {
		return 0, fmt.Errorf("%w: negative native component length", errs.ErrInvalidArgument)
	}
	if headerLength > maxNativeInt64-prefix {
		return 0, fmt.Errorf("%w: native header length overflows", errs.ErrShapeOverflow)
	}
	total := prefix + headerLength
	if payloadLength > maxNativeInt64-total {
		return 0, fmt.Errorf("%w: native file length overflows", errs.ErrShapeOverflow)
	}
	return total + payloadLength, nil
}

func appendNativeU32(buffer []byte, value uint32) []byte {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], value)
	return append(buffer, encoded[:]...)
}
