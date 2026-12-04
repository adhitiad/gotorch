// Package directml mendeklarasikan kontrak backend GPU DirectML yang opt-in.
// Package ini tidak memuat DirectML/DirectX runtime, tidak memanggil COM/driver,
// dan tidak mengeksekusi kernel fisik. Implementasi runtime nyata memerlukan
// Windows, toolchain integrasi, dan hardware/driver yang kompatibel.
package directml

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// BuildTag adalah opt-in compile-time untuk backend DirectML.
const BuildTag accelerator.BuildTag = "gotorch_directml"

// BackendName adalah label provenance untuk discovery/diagnostics.
const BackendName = "directml"

// Config mendeklarasikan target backend DirectML.
type Config struct {
	Enabled bool
	Device  accelerator.Device
}

func DefaultConfig() Config { return Config{} }

func (c Config) Validate() error {
	if !c.Enabled {
		return nil
	}
	if c.Device.Kind != accelerator.DeviceKindGPU {
		return fmt.Errorf("%w: directml config device kind %s", errs.ErrInvalidArgument, c.Device.Kind)
	}
	return c.Device.Validate()
}

type provider struct{ device accelerator.Device }

func (p provider) Discover(ctx context.Context) ([]accelerator.Descriptor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return []accelerator.Descriptor{{Device: p.device}}, nil
}

// Discover mengembalikan descriptor DirectML hanya saat build tag dan config aktif.
// Hasil ini adalah deklarasi kontrak, bukan bukti eksekusi hardware.
func Discover(ctx context.Context, config Config) (accelerator.DiscoveryResult, error) {
	if ctx == nil {
		return accelerator.DiscoveryResult{}, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return accelerator.DiscoveryResult{}, err
	}
	if err := config.Validate(); err != nil {
		return accelerator.DiscoveryResult{}, err
	}
	if !config.Enabled || !buildTagEnabled {
		return accelerator.DiscoveryResult{Runtime: platform.Current()}, nil
	}
	registry := &accelerator.BackendRegistry{}
	if err := registry.Register(accelerator.BackendRegistration{
		Name: BackendName, BuildTag: BuildTag, Kind: accelerator.DeviceKindGPU,
		Targets:  []platform.Target{platform.Current()},
		Provider: provider{device: config.Device},
	}); err != nil {
		return accelerator.DiscoveryResult{}, err
	}
	return registry.Discover(ctx, accelerator.CurrentDiscoveryOptions(BuildTag))
}

// Available melaporkan apakah runtime DirectML terdeteksi.
// Implementasi kontrak saat ini tidak melakukan probing vendor; selalu false.
func Available() bool { return false }
