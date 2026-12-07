package extension_test

import (
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/extension"
)

type testExtension struct {
	descriptor extension.Descriptor
}

func (e testExtension) Descriptor() extension.Descriptor { return e.descriptor }

func validDescriptor(name string) extension.Descriptor {
	return extension.Descriptor{
		Name:         name,
		Version:      "1.2.3",
		APIVersion:   extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityOperator},
		Description:  "Test extension",
		Metadata:     map[string]string{"origin": "test"},
	}
}

func TestParseVersion(t *testing.T) {
	version, err := extension.ParseVersion("12.3.0")
	if err != nil || version != (extension.Version{Major: 12, Minor: 3, Patch: 0}) {
		t.Fatalf("ParseVersion = %+v, %v", version, err)
	}
	for _, value := range []string{"", "1", "1.2", "1.2.3.4", "01.2.3", "1.a.3", "-1.2.3"} {
		if _, err := extension.ParseVersion(value); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("ParseVersion(%q) error = %v; want ErrInvalidArgument", value, err)
		}
	}
}

func TestDescriptorValidate(t *testing.T) {
	if err := validDescriptor("example-operator").Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	cases := []struct {
		name   string
		change func(*extension.Descriptor)
		want   error
	}{
		{"name", func(d *extension.Descriptor) { d.Name = "Bad_Name" }, errs.ErrInvalidArgument},
		{"version", func(d *extension.Descriptor) { d.Version = "auto" }, errs.ErrInvalidArgument},
		{"api", func(d *extension.Descriptor) { d.APIVersion++ }, extension.ErrIncompatibleAPI},
		{"unknown capability", func(d *extension.Descriptor) { d.Capabilities[0] = "script" }, errs.ErrInvalidArgument},
		{"duplicate capability", func(d *extension.Descriptor) {
			d.Capabilities = append(d.Capabilities, extension.CapabilityOperator)
		}, errs.ErrInvalidArgument},
		{"empty capability", func(d *extension.Descriptor) { d.Capabilities = nil }, errs.ErrInvalidArgument},
		{"description", func(d *extension.Descriptor) { d.Description = "" }, errs.ErrInvalidArgument},
		{"metadata key", func(d *extension.Descriptor) { d.Metadata["Bad Key"] = "x" }, errs.ErrInvalidArgument},
		{"credential", func(d *extension.Descriptor) { d.Metadata["api_key"] = "x" }, errs.ErrInvalidArgument},
		{"credential substring auth_token", func(d *extension.Descriptor) { d.Metadata["auth_token"] = "x" }, errs.ErrInvalidArgument},
		{"credential substring db_password", func(d *extension.Descriptor) { d.Metadata["db_password"] = "x" }, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			descriptor := validDescriptor("example-operator")
			tc.change(&descriptor)
			if err := descriptor.Validate(); !errors.Is(err, tc.want) {
				t.Fatalf("Validate error = %v; want %v", err, tc.want)
			}
		})
	}
}

func TestDescriptorClone(t *testing.T) {
	original := validDescriptor("example-operator")
	copied := original.Clone()
	copied.Capabilities[0] = extension.CapabilityTokenizer
	copied.Metadata["origin"] = "changed"
	if original.Capabilities[0] != extension.CapabilityOperator || original.Metadata["origin"] != "test" {
		t.Fatalf("Clone aliased the original: %+v", original)
	}
}

func TestRegistryResolve(t *testing.T) {
	reg := extension.NewRegistry()
	if err := reg.Register(testExtension{descriptor: validDescriptor("example-operator")}); err != nil {
		t.Fatal(err)
	}
	ext, ok := reg.Lookup("example-operator")
	if !ok || ext == nil {
		t.Fatal("Lookup failed")
	}
	if _, err := reg.Resolve("example-operator", extension.CapabilityOperator); err != nil {
		t.Fatalf("Resolve(operator): %v", err)
	}
	if _, err := reg.Resolve("example-operator", extension.CapabilityTokenizer); !errors.Is(err, extension.ErrCapabilityNotDeclared) {
		t.Fatalf("Resolve(tokenizer) error = %v; want ErrCapabilityNotDeclared", err)
	}
	if _, err := reg.Resolve("missing", extension.CapabilityOperator); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Resolve(missing) error = %v; want ErrUnsupportedOperation", err)
	}
	if _, err := reg.Resolve("example-operator", "unknown"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Resolve(unknown) error = %v; want ErrInvalidArgument", err)
	}
	if !reg.HasCapability(extension.CapabilityOperator) || reg.HasCapability(extension.CapabilityTokenizer) {
		t.Fatal("HasCapability reported the wrong state")
	}
}

func TestRegistryDescriptorsSortedAndCopied(t *testing.T) {
	reg := extension.NewRegistry()
	for _, name := range []string{"zeta-extension", "alpha-extension"} {
		if err := reg.Register(testExtension{descriptor: validDescriptor(name)}); err != nil {
			t.Fatal(err)
		}
	}
	descriptors := reg.Descriptors()
	if len(descriptors) != 2 || descriptors[0].Name != "alpha-extension" || descriptors[1].Name != "zeta-extension" {
		t.Fatalf("Descriptors = %+v", descriptors)
	}
	descriptors[0].Metadata["origin"] = "changed"
	again := reg.Descriptors()
	if again[0].Metadata["origin"] != "test" {
		t.Fatal("Descriptors returned an aliased map")
	}
}

func TestRegistryRejectsInvalidAndDuplicate(t *testing.T) {
	reg := extension.NewRegistry()
	bad := validDescriptor("bad")
	bad.APIVersion++
	if err := reg.Register(testExtension{descriptor: bad}); !errors.Is(err, extension.ErrIncompatibleAPI) {
		t.Fatalf("Register error = %v; want ErrIncompatibleAPI", err)
	}
	if err := reg.Register(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Register(nil) error = %v; want ErrInvalidArgument", err)
	}
	if err := reg.Register(testExtension{descriptor: validDescriptor("same")}); err != nil {
		t.Fatal(err)
	}
	if err := reg.Register(testExtension{descriptor: validDescriptor("same")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate Register error = %v; want ErrInvalidArgument", err)
	}
}

func TestRegistryLimits(t *testing.T) {
	reg := extension.NewRegistry()
	for i := 0; i < extension.MaxExtensions; i++ {
		name := fmt.Sprintf("extension-%03d", i)
		if err := reg.Register(testExtension{descriptor: validDescriptor(name)}); err != nil {
			t.Fatalf("Register(%q): %v", name, err)
		}
	}
	if err := reg.Register(testExtension{descriptor: validDescriptor("overflow")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("limit error = %v; want ErrInvalidArgument", err)
	}
}

func TestRegistryConcurrentRegistration(t *testing.T) {
	reg := extension.NewRegistry()
	var wg sync.WaitGroup
	errsCh := make(chan error, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			name := fmt.Sprintf("worker-%02d", i)
			if err := reg.Register(testExtension{descriptor: validDescriptor(name)}); err != nil {
				errsCh <- err
			}
			reg.Descriptors()
			reg.HasCapability(extension.CapabilityOperator)
		}(i)
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		t.Fatalf("concurrent Register: %v", err)
	}
	if got := len(reg.Descriptors()); got != 16 {
		t.Fatalf("registered %d extensions; want 16", got)
	}
}

func TestNilRegistry(t *testing.T) {
	var reg *extension.Registry
	if err := reg.Register(testExtension{descriptor: validDescriptor("example")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Register error = %v; want ErrInvalidArgument", err)
	}
	if _, ok := reg.Lookup("example"); ok {
		t.Fatal("nil registry returned an extension")
	}
	if _, err := reg.Resolve("example", extension.CapabilityOperator); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Resolve error = %v; want ErrInvalidArgument", err)
	}
	if descriptors := reg.Descriptors(); descriptors != nil {
		t.Fatalf("nil descriptors = %v; want nil", descriptors)
	}
	if reg.HasCapability(extension.CapabilityOperator) {
		t.Fatal("nil registry reported a capability")
	}
}
