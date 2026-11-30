package accelerator_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

type stubProvider struct {
	descriptors []accelerator.Descriptor
	err         error
	calls       int
}

func (p *stubProvider) Discover(context.Context) ([]accelerator.Descriptor, error) {
	p.calls++
	return p.descriptors, p.err
}

func cudaTag() accelerator.BuildTag { return accelerator.BuildTag("gotorch_cuda") }

func windowsAMD64() platform.Target { return platform.Target{OS: "windows", Arch: "amd64"} }

func linuxAMD64() platform.Target { return platform.Target{OS: "linux", Arch: "amd64"} }

func alternateTarget(current platform.Target) platform.Target {
	if current == windowsAMD64() {
		return linuxAMD64()
	}
	return windowsAMD64()
}

func validRegistration(name string, tag accelerator.BuildTag, kind accelerator.DeviceKind, targets ...platform.Target) accelerator.BackendRegistration {
	return accelerator.BackendRegistration{
		Name:     name,
		BuildTag: tag,
		Kind:     kind,
		Targets:  targets,
		Provider: &stubProvider{},
	}
}

func TestBuildTagValidation(t *testing.T) {
	valid := []accelerator.BuildTag{
		"gotorch_cuda",
		"gotorch_vulkan_1",
		"gotorch_amd.hip",
		"gotorch_arm-nn",
	}
	for _, tag := range valid {
		if !tag.Valid() {
			t.Errorf("BuildTag(%q).Valid() = false, want true", tag)
		}
		if err := tag.Validate(); err != nil {
			t.Errorf("BuildTag(%q).Validate() = %v, want nil", tag, err)
		}
	}
	if got := cudaTag().String(); got != "gotorch_cuda" {
		t.Fatalf("String() = %q, want %q", got, "gotorch_cuda")
	}

	invalid := []accelerator.BuildTag{
		"",
		"cuda",
		accelerator.BuildTagPrefix,
		accelerator.BuildTag(accelerator.BuildTagPrefix + strings.Repeat("x", 64)),
		"gotorch_cuda gpu",
		"gotorch_cuda/gpu",
		"gotorch_cuda\n",
	}
	for _, tag := range invalid {
		wantError(t, tag.Validate(), errs.ErrInvalidArgument)
	}
}

func TestBackendRegistrationValidation(t *testing.T) {
	valid := validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64(), linuxAMD64())
	if err := valid.Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil", err)
	}

	typedNil := validRegistration("typednil", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())
	var nilProvider *stubProvider
	typedNil.Provider = nilProvider

	invalid := []accelerator.BackendRegistration{
		validRegistration("", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64()),
		validRegistration("bad name", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64()),
		validRegistration(strings.Repeat("a", 65), cudaTag(), accelerator.DeviceKindGPU, windowsAMD64()),
		validRegistration("empty-tag", "", accelerator.DeviceKindGPU, windowsAMD64()),
		validRegistration("bad-tag", "cuda", accelerator.DeviceKindGPU, windowsAMD64()),
		validRegistration("cpu-kind", cudaTag(), accelerator.DeviceKindCPU, windowsAMD64()),
		validRegistration("bad-kind", cudaTag(), accelerator.DeviceKindInvalid, windowsAMD64()),
		validRegistration("no-targets", cudaTag(), accelerator.DeviceKindGPU),
		validRegistration("bad-target", cudaTag(), accelerator.DeviceKindGPU, platform.Target{OS: "plan9", Arch: "amd64"}),
		validRegistration("dup-target", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64(), windowsAMD64()),
		validRegistration("nil-provider", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64()),
		typedNil,
	}
	invalid[10].Provider = nil

	for _, registration := range invalid {
		wantError(t, registration.Validate(), errs.ErrInvalidArgument)
	}
}

func TestBackendRegistryRegistration(t *testing.T) {
	var nilRegistry *accelerator.BackendRegistry
	wantError(t, nilRegistry.Register(validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())), errs.ErrInvalidArgument)
	if nilRegistry.Backends() != nil {
		t.Fatal("nil registry returned backends")
	}

	registry := &accelerator.BackendRegistry{}
	registration := validRegistration("cuda", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())
	if err := registry.Register(registration); err != nil {
		t.Fatal(err)
	}
	wantError(t, registry.Register(registration), errs.ErrInvalidState)

	backends := registry.Backends()
	backends[0].Targets[0] = linuxAMD64()
	if got := registry.Backends()[0].Targets[0]; got != windowsAMD64() {
		t.Fatalf("Backends() exposed mutable state: %v", got)
	}

	for index := 0; index < 63; index++ {
		name := fmt.Sprintf("backend-%02d", index)
		if err := registry.Register(validRegistration(name, cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())); err != nil {
			t.Fatalf("register %s: %v", name, err)
		}
	}
	wantError(t, registry.Register(validRegistration("overflow", cudaTag(), accelerator.DeviceKindGPU, windowsAMD64())), errs.ErrInvalidState)
}

func TestDiscoveryOptionsValidation(t *testing.T) {
	tags := []accelerator.BuildTag{cudaTag()}
	options := accelerator.CurrentDiscoveryOptions(tags...)
	if options.Runtime != platform.Current() {
		t.Fatalf("runtime = %v, want %v", options.Runtime, platform.Current())
	}
	tags[0] = "mutated"
	if options.AllowedBuildTags[0] != cudaTag() {
		t.Fatal("CurrentDiscoveryOptions did not copy the allowlist")
	}
	if err := options.Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil", err)
	}

	invalid := []accelerator.DiscoveryOptions{
		{Runtime: platform.Target{OS: "plan9", Arch: "amd64"}},
		{Runtime: windowsAMD64(), AllowedBuildTags: []accelerator.BuildTag{"cuda"}},
		{Runtime: windowsAMD64(), AllowedBuildTags: []accelerator.BuildTag{cudaTag(), cudaTag()}},
	}
	for _, candidate := range invalid {
		wantError(t, candidate.Validate(), errs.ErrInvalidArgument)
	}

	tooMany := accelerator.DiscoveryOptions{Runtime: windowsAMD64(), AllowedBuildTags: make([]accelerator.BuildTag, 65)}
	for index := range tooMany.AllowedBuildTags {
		tooMany.AllowedBuildTags[index] = accelerator.BuildTag(fmt.Sprintf("gotorch_tag_%02d", index))
	}
	wantError(t, tooMany.Validate(), errs.ErrInvalidArgument)
}

func TestDiscoveryRejectsNilBoundary(t *testing.T) {
	var registry *accelerator.BackendRegistry
	_, err := registry.Discover(context.Background(), accelerator.CurrentDiscoveryOptions())
	wantError(t, err, errs.ErrInvalidArgument)

	registry = &accelerator.BackendRegistry{}
	var nilContext context.Context
	_, err = registry.Discover(nilContext, accelerator.CurrentDiscoveryOptions())
	wantError(t, err, errs.ErrInvalidArgument)

	var typedNilContext *stubContext
	_, err = registry.Discover(typedNilContext, accelerator.CurrentDiscoveryOptions())
	wantError(t, err, errs.ErrInvalidArgument)
}

type stubContext struct{ context.Context }
