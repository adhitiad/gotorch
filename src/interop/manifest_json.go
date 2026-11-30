package interop

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

var manifestTopLevelFields = map[string]struct{}{
	"manifest_version": {}, "matrix_version": {}, "architecture": {}, "status": {},
	"config": {}, "tokenizer": {}, "weights": {}, "dtypes": {},
	"operations": {}, "parity": {}, "fixtures": {},
}

var manifestRequiredFields = []string{
	"manifest_version", "matrix_version", "architecture", "status",
	"config", "tokenizer", "weights", "dtypes", "operations", "parity", "fixtures",
}

type manifestReader struct {
	dec    *json.Decoder
	limits ManifestLimits
	depth  int
}

func newManifestReader(data []byte, limits ManifestLimits) (*manifestReader, error) {
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: compatibility manifest is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	return &manifestReader{dec: dec, limits: limits}, nil
}

func (r *manifestReader) errorf(err error, format string, args ...any) error {
	return fmt.Errorf("manifest %s: %w", fmt.Sprintf(format, args...), err)
}

func (r *manifestReader) token(what string) (json.Token, error) {
	token, err := r.dec.Token()
	if err != nil {
		return nil, fmt.Errorf("%w: malformed manifest %s: %v", errs.ErrInvalidSerialization, what, err)
	}
	return token, nil
}

func (r *manifestReader) startObject(what string) error {
	token, err := r.token(what)
	if err != nil {
		return err
	}
	if token != json.Delim('{') {
		return fmt.Errorf("%w: manifest %s must be a JSON object", errs.ErrInvalidSerialization, what)
	}
	return r.enter(what)
}

func (r *manifestReader) endObject(what string) error {
	token, err := r.token(what)
	if err != nil {
		return err
	}
	if token != json.Delim('}') {
		return fmt.Errorf("%w: manifest %s object is not closed", errs.ErrInvalidSerialization, what)
	}
	r.depth--
	return nil
}

func (r *manifestReader) startArray(what string) error {
	token, err := r.token(what)
	if err != nil {
		return err
	}
	if token != json.Delim('[') {
		return fmt.Errorf("%w: manifest %s must be a JSON array", errs.ErrInvalidSerialization, what)
	}
	return r.enter(what)
}

func (r *manifestReader) endArray(what string) error {
	token, err := r.token(what)
	if err != nil {
		return err
	}
	if token != json.Delim(']') {
		return fmt.Errorf("%w: manifest %s array is not closed", errs.ErrInvalidSerialization, what)
	}
	r.depth--
	return nil
}

func (r *manifestReader) enter(what string) error {
	r.depth++
	if r.depth > r.limits.MaxDepth {
		return &ResourceLimitError{
			Limit: "manifest_depth", Actual: int64(r.depth), Allowed: int64(r.limits.MaxDepth),
		}
	}
	_ = what
	return nil
}

func (r *manifestReader) key(allowed, seen map[string]struct{}, fields *int, what string) (string, error) {
	token, err := r.token(what + " key")
	if err != nil {
		return "", err
	}
	key, ok := token.(string)
	if !ok {
		return "", fmt.Errorf("%w: manifest %s key is not a string", errs.ErrInvalidSerialization, what)
	}
	if err := r.validateString(key, what+" key"); err != nil {
		return "", err
	}
	if _, duplicate := seen[key]; duplicate {
		return "", fmt.Errorf("%w: duplicate manifest %s field %q", errs.ErrInvalidSerialization, what, key)
	}
	seen[key] = struct{}{}
	*fields++
	if *fields > r.limits.MaxObjectFields {
		return "", resourceCountLimit("manifest_object_fields", *fields, r.limits.MaxObjectFields)
	}
	if _, ok := allowed[key]; !ok {
		return "", fmt.Errorf("%w: unsupported manifest %s field %q", errs.ErrUnsupportedOperation, what, key)
	}
	return key, nil
}

func (r *manifestReader) more() bool { return r.dec.More() }

func (r *manifestReader) validateString(value, field string) error {
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: manifest %s is not valid UTF-8", errs.ErrInvalidSerialization, field)
	}
	if len(value) > r.limits.MaxStringBytes {
		return &ResourceLimitError{
			Limit: "manifest_string_bytes", Actual: int64(len(value)), Allowed: int64(r.limits.MaxStringBytes),
		}
	}
	for _, char := range value {
		if char < 0x20 {
			return fmt.Errorf("%w: manifest %s contains a control character", errs.ErrInvalidSerialization, field)
		}
	}
	return nil
}

func (r *manifestReader) raw(field string) (json.RawMessage, error) {
	var value json.RawMessage
	if err := r.dec.Decode(&value); err != nil {
		return nil, fmt.Errorf("%w: malformed manifest %s", errs.ErrInvalidSerialization, field)
	}
	return value, nil
}

func (r *manifestReader) stringValue(raw json.RawMessage, field string) (string, error) {
	var value string
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&value); err != nil {
		return "", fmt.Errorf("%w: manifest %s must be a string", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(dec); err != nil {
		return "", fmt.Errorf("manifest %s: %w", field, err)
	}
	return value, r.validateString(value, field)
}

func (r *manifestReader) uint32Value(raw json.RawMessage, field string) (uint32, error) {
	if !jsonNumberLiteral(raw) {
		return 0, fmt.Errorf("%w: manifest %s must be a non-negative integer", errs.ErrInvalidSerialization, field)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var value json.Number
	if err := dec.Decode(&value); err != nil {
		return 0, fmt.Errorf("%w: manifest %s must be a non-negative integer", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(dec); err != nil {
		return 0, fmt.Errorf("manifest %s: %w", field, err)
	}
	number, err := strconv.ParseUint(string(value), 10, 32)
	if err != nil {
		return 0, fmt.Errorf("%w: manifest %s must be a uint32", errs.ErrInvalidSerialization, field)
	}
	return uint32(number), nil
}

func (r *manifestReader) int64Value(raw json.RawMessage, field string) (int64, error) {
	if !jsonNumberLiteral(raw) {
		return 0, fmt.Errorf("%w: manifest %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var value json.Number
	if err := dec.Decode(&value); err != nil {
		return 0, fmt.Errorf("%w: manifest %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(dec); err != nil {
		return 0, fmt.Errorf("manifest %s: %w", field, err)
	}
	number, err := strconv.ParseInt(string(value), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%w: manifest %s must be an int64", errs.ErrInvalidSerialization, field)
	}
	return number, nil
}

// ParseModelCompatibilityManifest mengurai manifest dengan field tertutup dan batas ketat.
func ParseModelCompatibilityManifest(data []byte, limits ManifestLimits) (*ModelCompatibilityManifest, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "manifest_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	r, err := newManifestReader(data, limits)
	if err != nil {
		return nil, err
	}
	if err := r.startObject("root"); err != nil {
		return nil, err
	}
	manifest := &ModelCompatibilityManifest{}
	seen := make(map[string]struct{}, len(manifestTopLevelFields))
	fields := 0
	for r.more() {
		key, err := r.key(manifestTopLevelFields, seen, &fields, "root")
		if err != nil {
			return nil, err
		}
		value, err := r.raw(key)
		if err != nil {
			return nil, err
		}
		if err := r.assign(manifest, key, value); err != nil {
			return nil, err
		}
	}
	if err := r.endObject("root"); err != nil {
		return nil, err
	}
	if err := requireJSONEOF(r.dec); err != nil {
		return nil, err
	}
	for _, field := range manifestRequiredFields {
		if _, ok := seen[field]; !ok {
			return nil, fmt.Errorf("%w: manifest field %q is required", errs.ErrInvalidSerialization, field)
		}
	}
	if err := manifest.Validate(); err != nil {
		return nil, err
	}
	return manifest, nil
}

func (r *manifestReader) assign(manifest *ModelCompatibilityManifest, key string, raw json.RawMessage) error {
	switch key {
	case "manifest_version":
		value, err := r.uint32Value(raw, key)
		manifest.Version = value
		return err
	case "matrix_version":
		value, err := r.uint32Value(raw, key)
		manifest.MatrixVersion = value
		return err
	case "architecture":
		value, err := r.stringValue(raw, key)
		manifest.Architecture = value
		return err
	case "status":
		value, err := r.enumValue(raw, key, manifestStatusValues)
		if err != nil {
			return err
		}
		manifest.Status = decodeManifestStatus(value)
		return nil
	case "config":
		value, err := r.readConfig(raw)
		manifest.Config = value
		return err
	case "tokenizer":
		value, err := r.readTokenizer(raw)
		manifest.Tokenizer = value
		return err
	case "weights":
		value, err := r.readWeights(raw)
		manifest.Weights = value
		return err
	case "dtypes":
		value, err := r.readDTypes(raw)
		manifest.DTypes = value
		return err
	case "operations":
		value, err := r.readOperations(raw)
		manifest.Operations = value
		return err
	case "parity":
		value, err := r.readParity(raw)
		manifest.Parity = value
		return err
	case "fixtures":
		value, err := r.readFixtures(raw)
		manifest.Fixtures = value
		return err
	default:
		return fmt.Errorf("%w: unsupported manifest field %q", errs.ErrUnsupportedOperation, key)
	}
}

// ReadModelCompatibilityManifestFile membaca manifest dari berkas dengan batas ukuran.
func ReadModelCompatibilityManifestFile(path string, limits ManifestLimits) (*ModelCompatibilityManifest, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, limits.MaxFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "manifest_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	return ParseModelCompatibilityManifest(data, limits)
}
