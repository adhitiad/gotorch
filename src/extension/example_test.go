package extension_test

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/extension"
)

type exampleExtension struct{}

func (exampleExtension) Descriptor() extension.Descriptor {
	return extension.Descriptor{
		Name:         "example-tokenizer",
		Version:      "1.0.0",
		APIVersion:   extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityTokenizer},
		Description:  "Example tokenizer provider",
	}
}

func ExampleRegistry() {
	reg := extension.NewRegistry()
	if err := reg.Register(exampleExtension{}); err != nil {
		panic(err)
	}
	resolved, err := reg.Resolve("example-tokenizer", extension.CapabilityTokenizer)
	if err != nil {
		panic(err)
	}
	descriptor := resolved.Descriptor()
	fmt.Println(descriptor.Name, descriptor.Version, reg.HasCapability(extension.CapabilityTokenizer))
	// Output: example-tokenizer 1.0.0 true
}
