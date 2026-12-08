package extension

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestDescriptorValidatesPermissionsDependenciesLicense(t *testing.T) {
	d := validDescriptor("demo")
	d.License = "MIT"
	d.Permissions = []Permission{PermissionNetwork}
	d.Dependencies = []Dependency{{Name: "dep", Version: "1.0.0", License: "Apache-2.0"}}
	if err := d.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	bad := d.Clone()
	bad.Permissions = []Permission{PermissionNetwork, PermissionNetwork}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate permission err=%v", err)
	}

	bad = d.Clone()
	bad.Permissions = []Permission{Permission("root")}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown permission err=%v", err)
	}

	bad = d.Clone()
	bad.License = "MIT OR ???"
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad license err=%v", err)
	}

	bad = d.Clone()
	bad.Dependencies = []Dependency{{Name: "dep", Version: "bad", License: "MIT"}}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad dep version err=%v", err)
	}

	bad = d.Clone()
	bad.Dependencies = []Dependency{{Name: "dep", Version: "1.0.0", License: "MIT"}, {Name: "dep", Version: "1.0.0", License: "MIT"}}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate dep err=%v", err)
	}
}

func TestLoadPolicyCheck(t *testing.T) {
	d := validDescriptor("demo")
	d.License = "MIT"
	d.Permissions = []Permission{PermissionNetwork}
	d.Dependencies = []Dependency{{Name: "dep", Version: "1.0.0", License: "Apache-2.0"}}

	// Default policy denies dangerous permissions.
	if err := (LoadPolicy{}).Check(d); !errors.Is(err, ErrPermissionDenied) {
		t.Fatalf("err=%v want ErrPermissionDenied", err)
	}

	p := LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, AllowedLicenses: []string{"MIT", "Apache-2.0"}}
	if err := p.Check(d); err != nil {
		t.Fatalf("Check: %v", err)
	}

	p2 := LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, DeniedLicenses: []string{"GPL-3.0"}}
	if err := p2.Check(d); err != nil {
		t.Fatalf("Check: %v", err)
	}

	denied := LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, DeniedLicenses: []string{"MIT"}}
	if err := denied.Check(d); !errors.Is(err, ErrLicenseDenied) {
		t.Fatalf("err=%v want ErrLicenseDenied", err)
	}

	depDenied := LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, AllowedLicenses: []string{"MIT"}}
	if err := depDenied.Check(d); !errors.Is(err, ErrLicenseDenied) {
		t.Fatalf("err=%v want ErrLicenseDenied for dep", err)
	}

	missing := d.Clone()
	missing.License = ""
	mustHave := LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, AllowedLicenses: []string{"MIT"}}
	if err := mustHave.Check(missing); !errors.Is(err, ErrLicenseDenied) {
		t.Fatalf("err=%v want ErrLicenseDenied", err)
	}
}

func TestRegistryRegisterWithPolicy(t *testing.T) {
	ext := operatorExtensionFor() // has no permissions/license
	reg := NewRegistry()
	if err := reg.RegisterWithPolicy(ext, LoadPolicy{}); err != nil {
		t.Fatalf("RegisterWithPolicy: %v", err)
	}

	d := validDescriptor("net")
	d.Permissions = []Permission{PermissionNetwork}
	d.License = "MIT"
	ext2 := confExt{d: d}
	reg2 := NewRegistry()
	if err := reg2.RegisterWithPolicy(ext2, LoadPolicy{}); !errors.Is(err, ErrPermissionDenied) {
		t.Fatalf("err=%v want ErrPermissionDenied", err)
	}
	if err := reg2.RegisterWithPolicy(ext2, LoadPolicy{AllowedPermissions: []Permission{PermissionNetwork}, AllowedLicenses: []string{"MIT"}}); err != nil {
		t.Fatalf("RegisterWithPolicy allowed: %v", err)
	}
}
