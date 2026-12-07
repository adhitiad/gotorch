package hub

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// ModelCardLimits membatasi alokasi saat mengurai metadata model card.
type ModelCardLimits struct {
	MaxBytes       int
	MaxFields      int
	MaxStringBytes int
}

// DefaultModelCardLimits mengembalikan batas konservatif untuk metadata lokal.
func DefaultModelCardLimits() ModelCardLimits {
	return ModelCardLimits{MaxBytes: 1 << 20, MaxFields: 64, MaxStringBytes: 4096}
}

// Validate memeriksa bahwa semua batas positif.
func (l ModelCardLimits) Validate() error {
	if l.MaxBytes <= 0 || l.MaxFields <= 0 || l.MaxStringBytes <= 0 {
		return fmt.Errorf("%w: model card limits must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

// modelCardFields adalah daftar tertutup field model card yang diterima.
var modelCardFields = map[string]struct{}{
	"license":      {},
	"name":         {},
	"description":  {},
	"architecture": {},
	"tags":         {},
}

// ModelCard adalah subset metadata model card yang tervalidasi.
type ModelCard struct {
	License      string
	Name         string
	Description  string
	Architecture string
	Tags         []string
}

// Clone mengembalikan salinan bebas alias.
func (c *ModelCard) Clone() *ModelCard {
	if c == nil {
		return nil
	}
	copied := *c
	copied.Tags = append([]string(nil), c.Tags...)
	return &copied
}

// LicenseDisplay mengembalikan baris lisensi yang aman ditampilkan.
func (c *ModelCard) LicenseDisplay() string {
	if c == nil || strings.TrimSpace(c.License) == "" {
		return "License: unspecified (no license declared)"
	}
	return "License: " + c.License
}

// ParseModelCard mengurai subset JSON model card dengan batas ketat. Field di
// luar daftar tertutup, kunci duplikat, angka, JSON trailing, UTF-8 tidak valid,
// karakter kontrol, dan nilai melebihi batas ditolak.
func ParseModelCard(data []byte, limits ModelCardLimits) (*ModelCard, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if len(data) > limits.MaxBytes {
		return nil, fmt.Errorf("%w: model card is %d bytes, limit %d", errs.ErrInvalidArgument, len(data), limits.MaxBytes)
	}
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: model card is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if token, err := decoder.Token(); err != nil || token != json.Delim('{') {
		return nil, fmt.Errorf("%w: model card must be a JSON object", errs.ErrInvalidSerialization)
	}
	card := &ModelCard{}
	seen := make(map[string]struct{}, len(modelCardFields))
	fields := 0
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: malformed model card key", errs.ErrInvalidSerialization)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, fmt.Errorf("%w: model card key is not a string", errs.ErrInvalidSerialization)
		}
		if _, accepted := modelCardFields[key]; !accepted {
			return nil, fmt.Errorf("%w: unsupported model card field %q", errs.ErrUnsupportedOperation, key)
		}
		if _, duplicate := seen[key]; duplicate {
			return nil, fmt.Errorf("%w: duplicate model card field %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}
		fields++
		if fields > limits.MaxFields {
			return nil, fmt.Errorf("%w: model card has more than %d fields", errs.ErrInvalidArgument, limits.MaxFields)
		}
		if err := assignModelCardField(decoder, card, key, limits); err != nil {
			return nil, err
		}
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nil, fmt.Errorf("%w: model card is not closed", errs.ErrInvalidSerialization)
	}
	var extra json.RawMessage
	if err := decoder.Decode(&extra); err != io.EOF {
		return nil, fmt.Errorf("%w: trailing model card content", errs.ErrInvalidSerialization)
	}
	if strings.TrimSpace(card.License) != "" {
		if err := validateLicense(card.License, limits.MaxStringBytes); err != nil {
			return nil, err
		}
	}
	return card, nil
}

func assignModelCardField(decoder *json.Decoder, card *ModelCard, key string, limits ModelCardLimits) error {
	if key == "tags" {
		tags, err := decodeModelCardTags(decoder, limits)
		if err != nil {
			return err
		}
		card.Tags = tags
		return nil
	}
	var value string
	if err := decoder.Decode(&value); err != nil {
		return fmt.Errorf("%w: model card field %q must be a string", errs.ErrInvalidSerialization, key)
	}
	if err := validateModelCardString(key, value, limits.MaxStringBytes); err != nil {
		return err
	}
	switch key {
	case "license":
		card.License = value
	case "name":
		card.Name = value
	case "description":
		card.Description = value
	case "architecture":
		card.Architecture = value
	}
	return nil
}

func decodeModelCardTags(decoder *json.Decoder, limits ModelCardLimits) ([]string, error) {
	token, err := decoder.Token()
	if err != nil || token != json.Delim('[') {
		return nil, fmt.Errorf("%w: model card tags must be an array of strings", errs.ErrInvalidSerialization)
	}
	tags := make([]string, 0)
	for decoder.More() {
		if len(tags) >= limits.MaxFields {
			return nil, fmt.Errorf("%w: model card has too many tags", errs.ErrInvalidArgument)
		}
		var tag string
		if err := decoder.Decode(&tag); err != nil {
			return nil, fmt.Errorf("%w: model card tag must be a string", errs.ErrInvalidSerialization)
		}
		if err := validateModelCardString("tag", tag, limits.MaxStringBytes); err != nil {
			return nil, err
		}
		tags = append(tags, tag)
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim(']') {
		return nil, fmt.Errorf("%w: model card tags are not closed", errs.ErrInvalidSerialization)
	}
	return tags, nil
}

func validateModelCardString(field, value string, max int) error {
	if len(value) > max {
		return fmt.Errorf("%w: model card field %q is %d bytes, limit %d", errs.ErrInvalidArgument, field, len(value), max)
	}
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: model card field %q is not valid UTF-8", errs.ErrInvalidSerialization, field)
	}
	for _, r := range value {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return fmt.Errorf("%w: model card field %q contains a control character", errs.ErrInvalidSerialization, field)
		}
	}
	return nil
}

// validateLicense memeriksa bahwa identifier lisensi aman ditampilkan:
// tidak kosong, ASCII yang dapat dicetak, tanpa karakter kontrol atau baris baru.
func validateLicense(value string, max int) error {
	license := strings.TrimSpace(value)
	if license == "" || len(license) > max {
		return fmt.Errorf("%w: license identifier is invalid", errs.ErrInvalidArgument)
	}
	for _, r := range license {
		if r < 0x20 || r == 0x7f || r > 0x7e {
			return fmt.Errorf("%w: license identifier contains non-printable characters", errs.ErrInvalidArgument)
		}
	}
	return nil
}
