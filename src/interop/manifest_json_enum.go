package interop

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func jsonNumberLiteral(raw json.RawMessage) bool {
	value := bytes.TrimSpace(raw)
	if len(value) == 0 {
		return false
	}
	return value[0] == '-' || value[0] >= '0' && value[0] <= '9'
}

func (r *manifestReader) boolValue(raw json.RawMessage, field string) (bool, error) {
	var value bool
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&value); err != nil {
		return false, fmt.Errorf("%w: manifest %s must be a boolean", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(dec); err != nil {
		return false, fmt.Errorf("manifest %s: %w", field, err)
	}
	return value, nil
}

func (r *manifestReader) enumValue(raw json.RawMessage, field string, known map[string]struct{}) (string, error) {
	value, err := r.stringValue(raw, field)
	if err != nil {
		return "", err
	}
	if _, ok := known[value]; !ok {
		return "", fmt.Errorf("%w: manifest %s %q", errs.ErrInvalidArgument, field, value)
	}
	return value, nil
}

var manifestStatusValues = map[string]struct{}{
	"planned": {}, "experimental": {}, "supported": {}, "unsupported": {},
}

var manifestDimensionValues = map[string]struct{}{
	"config": {}, "tokenizer": {}, "weights": {}, "dtype": {}, "inference": {},
}

var manifestLayoutValues = map[string]struct{}{
	"single": {}, "sharded": {},
}

func decodeManifestStatus(value string) SupportStatus {
	switch value {
	case "planned":
		return StatusPlanned
	case "experimental":
		return StatusExperimental
	case "supported":
		return StatusSupported
	default:
		return StatusUnsupported
	}
}
