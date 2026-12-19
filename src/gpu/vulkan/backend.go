package vulkan

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// BuildTag adalah opt-in compile-time untuk backend Vulkan compute.
const BuildTag accelerator.BuildTag = "gotorch_vulkan"

// BackendName adalah label provenance untuk discovery/diagnostics.
const BackendName = "vulkan"

// Config mendeklarasikan target backend Vulkan compute.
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
		return fmt.Errorf("%w: vulkan config device kind %s", errs.ErrInvalidArgument, c.Device.Kind)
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

// Discover mengembalikan descriptor Vulkan hanya saat build tag dan config aktif.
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

var availableOnce sync.Once
var availableResult bool

// Available melaporkan apakah runtime Vulkan fisik terdeteksi di host ini.
// Pada build tag/stub non-Windows hasilnya selalu false. Pada Windows dengan
// build tag gotorch_vulkan, ia melakukan probing ringan (memuat loader dan
// memeriksa keberadaan perangkat dengan queue compute). Hasil cache setelah
// pemanggilan pertama. Deteksi bukan bukti eksekusi kernel; bukti eksekusi
// hanya dari tes hardware-gated di paket ini.
func Available() bool {
	availableOnce.Do(func() { availableResult = probeAvailable() })
	return availableResult
}
