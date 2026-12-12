package interop

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// decodeArtifactJSONStrict mengurai JSON manifest artefak secara ketat:
// ukuran dibatasi, UTF-8 wajib valid, kunci duplikat pada level objek mana
// pun ditolak, field yang tidak dikenal ditolak, dan tidak boleh ada
// konten setelah nilai pertama. Pesan error tidak menyertakan isi JSON.
func decodeArtifactJSONStrict(data []byte, limits ArtifactContractLimits, target any) error {
	if int64(len(data)) > limits.MaxManifestBytes {
		return &ResourceLimitError{Limit: "artifact_manifest_bytes", Actual: int64(len(data)), Allowed: limits.MaxManifestBytes}
	}
	if !utf8.Valid(data) {
		return fmt.Errorf("%w: artifact manifest is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	if err := scanArtifactJSONDuplicates(data, limits.MaxParserDepth); err != nil {
		return err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return fmt.Errorf("%w: malformed artifact manifest JSON: %v", errs.ErrInvalidSerialization, err)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return err
	}
	return nil
}

func scanArtifactJSONDuplicates(data []byte, maxDepth int) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := walkArtifactJSONValue(decoder, 0, maxDepth); err != nil {
		return err
	}
	if _, err := decoder.Token(); err != io.EOF {
		return fmt.Errorf("%w: trailing artifact manifest JSON content", errs.ErrInvalidSerialization)
	}
	return nil
}

func walkArtifactJSONValue(decoder *json.Decoder, depth, maxDepth int) error {
	if depth > maxDepth {
		return &ResourceLimitError{Limit: "artifact_parser_depth", Actual: int64(depth), Allowed: int64(maxDepth)}
	}
	token, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("%w: malformed artifact manifest JSON", errs.ErrInvalidSerialization)
	}
	delim, isDelim := token.(json.Delim)
	if !isDelim {
		return nil
	}
	switch delim {
	case '{':
		seen := make(map[string]struct{})
		for decoder.More() {
			keyToken, err := decoder.Token()
			if err != nil {
				return fmt.Errorf("%w: malformed artifact manifest JSON object key", errs.ErrInvalidSerialization)
			}
			key, ok := keyToken.(string)
			if !ok {
				return fmt.Errorf("%w: artifact manifest JSON object key is not a string", errs.ErrInvalidSerialization)
			}
			if _, dup := seen[key]; dup {
				return fmt.Errorf("%w: duplicate artifact manifest JSON key %q", errs.ErrInvalidSerialization, key)
			}
			seen[key] = struct{}{}
			if err := walkArtifactJSONValue(decoder, depth+1, maxDepth); err != nil {
				return err
			}
		}
		if _, err := decoder.Token(); err != nil {
			return fmt.Errorf("%w: artifact manifest JSON object is not closed", errs.ErrInvalidSerialization)
		}
		return nil
	case '[':
		for decoder.More() {
			if err := walkArtifactJSONValue(decoder, depth+1, maxDepth); err != nil {
				return err
			}
		}
		if _, err := decoder.Token(); err != nil {
			return fmt.Errorf("%w: artifact manifest JSON array is not closed", errs.ErrInvalidSerialization)
		}
		return nil
	default:
		return fmt.Errorf("%w: unexpected artifact manifest JSON delimiter %q", errs.ErrInvalidSerialization, string(delim))
	}
}
