package interop

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Helper validasi string/token/digest untuk kontrak artefak. Semua
// helper menolak nilai yang tidak valid sebelum alokasi yang sebanding
// dengan nilai yang dikendalikan produser.
func validateArtifactContractString(value string, maxBytes int, field string, allowEmpty bool) error {
	if !allowEmpty && value == "" {
		return fmt.Errorf("%w: %s is empty", errs.ErrInvalidArgument, field)
	}
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: %s is not valid UTF-8", errs.ErrInvalidArgument, field)
	}
	if len(value) > maxBytes {
		return &ResourceLimitError{Limit: "artifact_string_bytes", Actual: int64(len(value)), Allowed: int64(maxBytes)}
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: %s contains a control character", errs.ErrInvalidArgument, field)
		}
	}
	return nil
}

// validateArtifactToken menerima token kanonik huruf kecil: diawali huruf
// atau digit, diikuti huruf kecil, digit, titik, garis bawah, atau strip.
func validateArtifactToken(value string, maxBytes int, field string) error {
	if err := validateArtifactContractString(value, maxBytes, field, false); err != nil {
		return err
	}
	if strings.TrimSpace(value) != value {
		return fmt.Errorf("%w: %s %q has surrounding whitespace", errs.ErrInvalidArgument, field, value)
	}
	for i := 0; i < len(value); i++ {
		c := value[i]
		ok := c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return fmt.Errorf("%w: %s %q is not a canonical lowercase token", errs.ErrInvalidArgument, field, value)
		}
	}
	return nil
}

// validateArtifactIdentifier menerima identitas produser yang boleh
// memuat huruf besar, garis miring, dan titik dua (mis. "org/model:rev").
func validateArtifactIdentifier(value string, maxBytes int, field string) error {
	if err := validateArtifactContractString(value, maxBytes, field, false); err != nil {
		return err
	}
	if strings.TrimSpace(value) != value {
		return fmt.Errorf("%w: %s %q has surrounding whitespace", errs.ErrInvalidArgument, field, value)
	}
	for _, r := range value {
		ok := r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' ||
			r == '.' || r == '_' || r == '-' || r == '/' || r == ':' || r == '@'
		if !ok {
			return fmt.Errorf("%w: %s %q contains an unsupported character", errs.ErrInvalidArgument, field, value)
		}
	}
	return nil
}

func validSHA256Digest(value string) bool {
	const prefix = "sha256:"
	if len(value) != len(prefix)+64 || !strings.HasPrefix(value, prefix) {
		return false
	}
	for _, r := range value[len(prefix):] {
		ok := r >= '0' && r <= '9' || r >= 'a' && r <= 'f'
		if !ok {
			return false
		}
	}
	return true
}

func validateArtifactDigestField(value string, field string) error {
	if value == "" {
		return nil
	}
	if !validSHA256Digest(value) {
		return fmt.Errorf("%w: %s %q is not a sha256:<64 lowercase hex> digest", errs.ErrInvalidArgument, field, value)
	}
	return nil
}

func strictlyAscendingArtifactStrings(values []string) bool {
	for i := 1; i < len(values); i++ {
		if values[i-1] >= values[i] {
			return false
		}
	}
	return true
}

func checkedArtifactAdd(a int64, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: negative artifact byte count", errs.ErrInvalidArgument)
	}
	if a > maxSafetensorsInt64-b {
		return 0, fmt.Errorf("%w: artifact byte count overflows", errs.ErrShapeOverflow)
	}
	return a + b, nil
}
