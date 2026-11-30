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
