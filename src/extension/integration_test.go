package extension_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/extension"
	"github.com/adhitiad/gotorch/src/registry"
)

func TestExtensionCapabilitiesDoNotRelaxRegistryValidation(t *testing.T) {
	extensions := extension.NewRegistry()
	descriptor := validDescriptor("registry-guard")
	descriptor.Capabilities = []extension.Capability{
		extension.CapabilityDiagnostics,
		extension.CapabilityBackend,
	}
	descriptor.Metadata["origin"] = "untrusted-fixture"
	if err := extensions.Register(testExtension{descriptor: descriptor}); err != nil {
		t.Fatal(err)
	}
	for _, capability := range descriptor.Capabilities {
		provider, err := extensions.Resolve(descriptor.Name, capability)
		if err != nil || provider == nil {
			t.Fatalf("Resolve(%q) = %T, %v", capability, provider, err)
		}
	}
	if !extensions.HasCapability(extension.CapabilityDiagnostics) ||
		!extensions.HasCapability(extension.CapabilityBackend) {
		t.Fatal("declared capabilities are not visible to consumers")
	}

	cases := []struct {
		name string
		data string
		want error
	}{
		{
			name: "unknown field",
			data: `{"schema_version":1,"entries":[],"capabilities":["diagnostics"]}`,
			want: errs.ErrInvalidSerialization,
		},
		{
			name: "schema version",
			data: `{"schema_version":3,"entries":[]}`,
			want: errs.ErrUnsupportedSerializationVersion,
		},
		{
			name: "path traversal",
			data: `{"schema_version":1,"entries":[{"name":"bad","version":"1.0.0",` +
				`"directory":"../outside","description":"bad","artifacts":[]}]}`,
			want: errs.ErrInvalidArgument,
		},
		{
			name: "bad digest",
			data: `{"schema_version":1,"entries":[{"name":"bad","version":"1.0.0",` +
				`"directory":"model","description":"bad","artifacts":` +
				`[{"path":"config.json","digest":"short"}]}]}`,
			want: errs.ErrInvalidArgument,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := registry.Parse([]byte(tc.data), registry.DefaultLimits()); !errors.Is(err, tc.want) {
				t.Fatalf("registry.Parse error = %v; want %v", err, tc.want)
			}
		})
	}
}
