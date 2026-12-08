package extension

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Version adalah bentuk ketat dari major.minor.patch tanpa metadata build.
// Kebijakan SemVer penuh berada di bawah P13-001.
type Version struct {
	Major int
	Minor int
	Patch int
}

// String mengembalikan versi dalam bentuk kanonik.
func (v Version) String() string {
	return fmt.Sprintf("%d.%d.%d", v.Major, v.Minor, v.Patch)
}

// ParseVersion menerima hanya tiga bilangan desimal tanpa nol di depan.
func ParseVersion(value string) (Version, error) {
	var version Version
	if value == "" || len(value) > MaxVersionBytes {
		return version, fmtInvalidArgument("extension version must be between 1 and %d bytes", MaxVersionBytes)
	}
	parts := strings.Split(value, ".")
	if len(parts) != 3 {
		return version, fmtInvalidArgument("extension version %q must be major.minor.patch", value)
	}
	numbers := []*int{&version.Major, &version.Minor, &version.Patch}
	for i, part := range parts {
		if part == "" || (len(part) > 1 && part[0] == '0') {
			return version, fmtInvalidArgument("extension version %q has an invalid component", value)
		}
		for j := 0; j < len(part); j++ {
			if part[j] < '0' || part[j] > '9' {
				return version, fmtInvalidArgument("extension version %q has a non-decimal component", value)
			}
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return version, fmtInvalidArgument("extension version %q is out of range", value)
		}
		*numbers[i] = n
	}
	return version, nil
}

// Descriptor adalah identitas dan deklarasi kapabilitas sebuah ekstensi.
type Descriptor struct {
	Name         string            `json:"name"`
	Version      string            `json:"version"`
	APIVersion   int               `json:"api_version"`
	Capabilities []Capability      `json:"capabilities"`
	Description  string            `json:"description"`
	Metadata     map[string]string `json:"metadata,omitempty"`
	License      string            `json:"license,omitempty"`
	Permissions  []Permission      `json:"permissions,omitempty"`
	Dependencies []Dependency      `json:"dependencies,omitempty"`
}

// Clone mengembalikan salinan bebas alias dari descriptor.
func (d Descriptor) Clone() Descriptor {
	d.Capabilities = append([]Capability(nil), d.Capabilities...)
	if d.Metadata != nil {
		metadata := make(map[string]string, len(d.Metadata))
		for key, value := range d.Metadata {
			metadata[key] = value
		}
		d.Metadata = metadata
	}
	d.Permissions = append([]Permission(nil), d.Permissions...)
	deps := make([]Dependency, len(d.Dependencies))
	copy(deps, d.Dependencies)
	d.Dependencies = deps
	return d
}

// Validate memeriksa nama, versi, API, kapabilitas, deskripsi dan metadata.
func (d Descriptor) Validate() error {
	if err := validateName(d.Name); err != nil {
		return err
	}
	if _, err := ParseVersion(d.Version); err != nil {
		return err
	}
	if d.APIVersion != APIVersion {
		return fmt.Errorf("%w: descriptor API version %d, want %d", ErrIncompatibleAPI, d.APIVersion, APIVersion)
	}
	if len(d.Capabilities) == 0 || len(d.Capabilities) > MaxCapabilities {
		return fmtInvalidArgument("capability count must be between 1 and %d", MaxCapabilities)
	}
	seen := make(map[Capability]struct{}, len(d.Capabilities))
	for _, capability := range d.Capabilities {
		if err := capability.Validate(); err != nil {
			return err
		}
		if _, exists := seen[capability]; exists {
			return fmtInvalidArgument("duplicate extension capability %q", capability)
		}
		seen[capability] = struct{}{}
	}
	if d.Description == "" || len(d.Description) > MaxDescriptionBytes {
		return fmtInvalidArgument("description must be between 1 and %d bytes", MaxDescriptionBytes)
	}
	if err := validateMetadata(d.Metadata); err != nil {
		return err
	}
	if d.License != "" {
		if err := validateLicenseID(d.License); err != nil {
			return err
		}
	}
	if len(d.Permissions) > MaxPermissions {
		return fmtInvalidArgument("permission count exceeds %d", MaxPermissions)
	}
	seenPerm := make(map[Permission]struct{}, len(d.Permissions))
	for _, perm := range d.Permissions {
		if err := perm.Validate(); err != nil {
			return err
		}
		if _, exists := seenPerm[perm]; exists {
			return fmtInvalidArgument("duplicate extension permission %q", perm)
		}
		seenPerm[perm] = struct{}{}
	}
	if len(d.Dependencies) > MaxDependencies {
		return fmtInvalidArgument("dependency count exceeds %d", MaxDependencies)
	}
	seenDep := make(map[string]struct{}, len(d.Dependencies))
	for _, dep := range d.Dependencies {
		if err := dep.Validate(); err != nil {
			return err
		}
		key := dep.Name + "@" + dep.Version
		if _, exists := seenDep[key]; exists {
			return fmtInvalidArgument("duplicate extension dependency %q", key)
		}
		seenDep[key] = struct{}{}
	}
	return nil
}

func validateName(name string) error {
	if name == "" || len(name) > MaxNameBytes {
		return fmtInvalidArgument("extension name must be between 1 and %d bytes", MaxNameBytes)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		letter := c >= 'a' && c <= 'z'
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' {
			return fmtInvalidArgument("extension name %q contains an invalid character", name)
		}
	}
	if name[0] < 'a' || name[0] > 'z' {
		return fmtInvalidArgument("extension name %q must start with a letter", name)
	}
	return nil
}

func validateMetadata(metadata map[string]string) error {
	if len(metadata) > MaxMetadataEntries {
		return fmtInvalidArgument("metadata entry limit %d exceeded", MaxMetadataEntries)
	}
	for key, value := range metadata {
		if key == "" || len(key) > MaxMetadataKeyBytes {
			return fmtInvalidArgument("metadata key must be between 1 and %d bytes", MaxMetadataKeyBytes)
		}
		for i := 0; i < len(key); i++ {
			c := key[i]
			if !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '_' && c != '-' && c != '.' {
				return fmtInvalidArgument("metadata key %q contains an invalid character", key)
			}
		}
		if len(value) > MaxMetadataValueBytes {
			return fmtInvalidArgument("metadata value for %q exceeds %d bytes", key, MaxMetadataValueBytes)
		}
		// Denylist substring (bukan exact-match) agar kunci seperti
		// "auth_token" atau "db_password" ikut tertolak, konsisten dengan
		// validasi metadata src/registry.
		lk := strings.ToLower(key)
		for _, bad := range []string{"token", "secret", "password", "credential", "api_key", "private_key"} {
			if strings.Contains(lk, bad) {
				return fmtInvalidArgument("metadata key %q must not carry credentials", key)
			}
		}
	}
	return nil
}

func fmtInvalidArgument(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{errs.ErrInvalidArgument}, args...)...)
}
