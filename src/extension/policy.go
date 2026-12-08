package extension

import (
	"fmt"
	"strings"
)

// Permission adalah deklarasi izin berbahaya yang diminta extension.
type Permission string

const (
	PermissionFilesystem Permission = "filesystem"
	PermissionNetwork    Permission = "network"
	PermissionProcess    Permission = "process"
	PermissionDevice     Permission = "device"
)

var allowedPermissions = map[Permission]struct{}{
	PermissionFilesystem: {},
	PermissionNetwork:    {},
	PermissionProcess:    {},
	PermissionDevice:     {},
}

func (p Permission) Valid() bool {
	_, ok := allowedPermissions[p]
	return ok
}

func (p Permission) Validate() error {
	if !p.Valid() {
		return fmtInvalidArgument("unknown extension permission %q", p)
	}
	return nil
}

const (
	MaxPermissions   = 4
	MaxDependencies  = 16
	MaxLicenseBytes  = 64
	MaxDepNameBytes  = 64
	MaxDepVersionMax = 32
)

// Dependency adalah dependensi yang dideklarasikan extension.
type Dependency struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	License string `json:"license,omitempty"`
}

func (d Dependency) Validate() error {
	if err := validateName(d.Name); err != nil {
		return fmtInvalidArgument("dependency name: %v", err)
	}
	if _, err := ParseVersion(d.Version); err != nil {
		return fmtInvalidArgument("dependency %q version: %v", d.Name, err)
	}
	if d.License != "" {
		if err := validateLicenseID(d.License); err != nil {
			return fmtInvalidArgument("dependency %q license: %v", d.Name, err)
		}
	}
	return nil
}

// LoadPolicy membatasi extension yang boleh didaftarkan.
type LoadPolicy struct {
	AllowedPermissions []Permission
	AllowedLicenses    []string
	DeniedLicenses     []string
}

func (p LoadPolicy) Validate() error {
	seen := map[Permission]struct{}{}
	for _, perm := range p.AllowedPermissions {
		if err := perm.Validate(); err != nil {
			return err
		}
		if _, ok := seen[perm]; ok {
			return fmtInvalidArgument("duplicate allowed permission %q", perm)
		}
		seen[perm] = struct{}{}
	}
	if err := validateLicenseList(p.AllowedLicenses, "allowed license"); err != nil {
		return err
	}
	if err := validateLicenseList(p.DeniedLicenses, "denied license"); err != nil {
		return err
	}
	allowed := map[string]struct{}{}
	for _, l := range p.AllowedLicenses {
		allowed[strings.ToLower(l)] = struct{}{}
	}
	for _, l := range p.DeniedLicenses {
		if _, ok := allowed[strings.ToLower(l)]; ok {
			return fmtInvalidArgument("license %q is both allowed and denied", l)
		}
	}
	return nil
}

// Check memeriksa descriptor terhadap policy. Policy kosong menolak permission
// berbahaya yang dideklarasikan dan tidak membatasi lisensi.
func (p LoadPolicy) Check(d Descriptor) error {
	if err := p.Validate(); err != nil {
		return err
	}
	allowedPerms := map[Permission]struct{}{}
	for _, perm := range p.AllowedPermissions {
		allowedPerms[perm] = struct{}{}
	}
	for _, perm := range d.Permissions {
		if _, ok := allowedPerms[perm]; !ok {
			return fmt.Errorf("%w: permission %q is not allowed by policy", ErrPermissionDenied, perm)
		}
	}
	if err := checkLicensePolicy(d.License, p); err != nil {
		return err
	}
	for _, dep := range d.Dependencies {
		if dep.License != "" {
			if err := checkLicensePolicy(dep.License, p); err != nil {
				return fmt.Errorf("dependency %q: %w", dep.Name, err)
			}
		}
	}
	return nil
}

func checkLicensePolicy(license string, p LoadPolicy) error {
	if license == "" {
		if len(p.AllowedLicenses) > 0 {
			return fmt.Errorf("%w: license is required by policy", ErrLicenseDenied)
		}
		return nil
	}
	lic := strings.ToLower(license)
	for _, denied := range p.DeniedLicenses {
		if lic == strings.ToLower(denied) {
			return fmt.Errorf("%w: license %q is denied", ErrLicenseDenied, license)
		}
	}
	if len(p.AllowedLicenses) > 0 {
		for _, allowed := range p.AllowedLicenses {
			if lic == strings.ToLower(allowed) {
				return nil
			}
		}
		return fmt.Errorf("%w: license %q is not in allowlist", ErrLicenseDenied, license)
	}
	return nil
}

func validateLicenseID(value string) error {
	if value == "" || len(value) > MaxLicenseBytes {
		return fmtInvalidArgument("license must be between 1 and %d bytes", MaxLicenseBytes)
	}
	for i := 0; i < len(value); i++ {
		c := value[i]
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '+'
		if !ok {
			return fmtInvalidArgument("license %q contains an invalid character", value)
		}
	}
	return nil
}

func validateLicenseList(values []string, label string) error {
	seen := map[string]struct{}{}
	for _, v := range values {
		if err := validateLicenseID(v); err != nil {
			return fmtInvalidArgument("%s: %v", label, err)
		}
		k := strings.ToLower(v)
		if _, ok := seen[k]; ok {
			return fmtInvalidArgument("duplicate %s %q", label, v)
		}
		seen[k] = struct{}{}
	}
	return nil
}
