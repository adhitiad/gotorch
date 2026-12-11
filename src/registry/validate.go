package registry

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func sortStrings(values []string) { sort.Strings(values) }

func validateFilePath(path string) error {
	if path == "" || len(path) > MaxPathBytes || strings.ContainsRune(path, 0) {
		return fmt.Errorf("%w: invalid registry file path", errs.ErrInvalidArgument)
	}
	return nil
}

func validateName(name string) error {
	if name == "" || len(name) > MaxNameBytes {
		return fmt.Errorf("%w: model name must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxNameBytes)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		letter := c >= 'a' && c <= 'z'
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' {
			return fmt.Errorf("%w: model name %q contains an invalid character", errs.ErrInvalidArgument, name)
		}
	}
	if name[0] < 'a' || name[0] > 'z' {
		return fmt.Errorf("%w: model name %q must start with a letter", errs.ErrInvalidArgument, name)
	}
	return nil
}

func validateVersion(version string) error {
	if version == "" || len(version) > MaxVersionBytes {
		return fmt.Errorf("%w: model version must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxVersionBytes)
	}
	parts := strings.Split(version, ".")
	if len(parts) != 3 {
		return fmt.Errorf("%w: model version %q must be major.minor.patch", errs.ErrInvalidArgument, version)
	}
	for _, part := range parts {
		if part == "" || (len(part) > 1 && part[0] == '0') {
			return fmt.Errorf("%w: model version %q has an invalid component", errs.ErrInvalidArgument, version)
		}
		if _, err := strconv.Atoi(part); err != nil {
			return fmt.Errorf("%w: model version %q has an invalid component", errs.ErrInvalidArgument, version)
		}
	}
	return nil
}

func validateRelativePath(path string, maxBytes int, label string) error {
	if path == "" || len(path) > maxBytes {
		return fmt.Errorf("%w: %s must be between 1 and %d bytes", errs.ErrInvalidArgument, label, maxBytes)
	}
	if strings.HasPrefix(path, "/") || strings.Contains(path, "\\") || strings.ContainsRune(path, ':') {
		return fmt.Errorf("%w: %s %q must be relative", errs.ErrInvalidArgument, label, path)
	}
	for _, segment := range strings.Split(path, "/") {
		if segment == "" || segment == "." || segment == ".." {
			return fmt.Errorf("%w: %s %q has an invalid segment", errs.ErrInvalidArgument, label, path)
		}
		for i := 0; i < len(segment); i++ {
			c := segment[i]
			letter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
			digit := c >= '0' && c <= '9'
			if !letter && !digit && c != '-' && c != '_' && c != '.' {
				return fmt.Errorf("%w: %s %q contains an invalid character", errs.ErrInvalidArgument, label, path)
			}
		}
	}
	return nil
}

func validateDigest(digest string) error {
	if len(digest) != 64 {
		return fmt.Errorf("%w: artifact digest must be 64 hex characters", errs.ErrInvalidArgument)
	}
	for i := 0; i < len(digest); i++ {
		c := digest[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return fmt.Errorf("%w: artifact digest must be lowercase hex", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateSlug(value string, maxBytes int, label string) error {
	if value == "" || len(value) > maxBytes {
		return fmt.Errorf("%w: %s must be between 1 and %d bytes", errs.ErrInvalidArgument, label, maxBytes)
	}
	// Segmen path khusus "." dan ".." ditolak (bug-hunt D10):
	// sebagai nama direktori revisi/alias keduanya runtuh lewat
	// filepath.Join/Clean sehingga artefak terpublish di luar
	// direktori revisi yang dimaksud.
	if value == "." || value == ".." {
		return fmt.Errorf("%w: %s %q is not a valid slug", errs.ErrInvalidArgument, label, value)
	}
	for i := 0; i < len(value); i++ {
		c := value[i]
		letter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' && c != '_' && c != '.' {
			return fmt.Errorf("%w: %s %q contains an invalid character", errs.ErrInvalidArgument, label, value)
		}
	}
	return nil
}

func validateStringList(values []string, maxItems, maxBytes int, label string) error {
	if len(values) > maxItems {
		return fmt.Errorf("%w: %s limit %d exceeded", errs.ErrInvalidArgument, label, maxItems)
	}
	seen := make(map[string]struct{}, len(values))
	for _, v := range values {
		if err := validateSlug(v, maxBytes, label); err != nil {
			return err
		}
		if _, ok := seen[v]; ok {
			return fmt.Errorf("%w: duplicate %s %q", errs.ErrInvalidArgument, label, v)
		}
		seen[v] = struct{}{}
	}
	return nil
}

func validateOptionalText(value string, maxBytes int, label string) error {
	if value == "" {
		return nil
	}
	if len(value) > maxBytes || strings.ContainsRune(value, 0) {
		return fmt.Errorf("%w: %s must be at most %d bytes", errs.ErrInvalidArgument, label, maxBytes)
	}
	return nil
}

func validateMetadata(metadata map[string]string) error {
	if len(metadata) > MaxMetadataEntries {
		return fmt.Errorf("%w: metadata limit %d exceeded", errs.ErrInvalidArgument, MaxMetadataEntries)
	}
	for k, v := range metadata {
		if err := validateSlug(k, MaxMetadataKeyBytes, "metadata key"); err != nil {
			return err
		}
		lk := strings.ToLower(k)
		for _, bad := range []string{"token", "secret", "password", "credential", "api_key", "private_key"} {
			if strings.Contains(lk, bad) {
				return fmt.Errorf("%w: metadata key %q is not allowed", errs.ErrInvalidArgument, k)
			}
		}
		if len(v) > MaxMetadataValueBytes || strings.ContainsRune(v, 0) {
			return fmt.Errorf("%w: metadata value for %q must be at most %d bytes", errs.ErrInvalidArgument, k, MaxMetadataValueBytes)
		}
	}
	return nil
}

func validateOptionalSlug(value string, maxBytes int, label string) error {
	if value == "" {
		return nil
	}
	return validateSlug(value, maxBytes, label)
}

func validateNoSecretMaterial(value, label string) error {
	if value == "" {
		return nil
	}
	lower := strings.ToLower(value)
	for _, bad := range []string{"-----begin private key-----", "-----begin rsa private key-----", "-----begin ec private key-----", "-----begin openssh private key-----"} {
		if strings.Contains(lower, bad) {
			return fmt.Errorf("%w: %s must not contain private key material", errs.ErrInvalidArgument, label)
		}
	}
	return nil
}
