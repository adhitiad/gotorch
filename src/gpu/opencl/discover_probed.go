package opencl

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// ProbedDevice adalah hasil discovery OpenCL nyata yang dipetakan ke kontrak
// accelerator GoTorch. Ini bukti probing runtime/device, bukan bukti eksekusi
// kernel atau alokasi/transfer device memory.
type ProbedDevice struct {
	Info         DeviceInfo
	Descriptor   accelerator.Descriptor
	Capabilities accelerator.Capabilities
}

// DiscoverProbed melakukan probing OpenCL GPU device nyata dan memetakannya ke
// descriptor/capability GoTorch. Jika runtime OpenCL tidak tersedia atau tidak
// ada device GPU, hasilnya kosong tanpa error. Execution tetap tidak tersedia.
func DiscoverProbed(ctx context.Context) ([]ProbedDevice, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	devs, err := ProbeGPUDevices()
	if err != nil {
		return nil, err
	}
	out := make([]ProbedDevice, 0, len(devs))
	for i, d := range devs {
		id := sanitizeDeviceID(fmt.Sprintf("opencl:%d:%s", i, d.Name))
		dev := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: id}
		if err := dev.Validate(); err != nil {
			// Fallback to stable numeric id.
			dev = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: fmt.Sprintf("opencl:%d", i)}
		}
		desc := accelerator.Descriptor{Device: dev, Capabilities: 0}
		out = append(out, ProbedDevice{Info: d, Descriptor: desc, Capabilities: 0})
	}
	return out, nil
}

func sanitizeDeviceID(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "opencl:unknown"
	}
	var b strings.Builder
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == ':', r == '-', r == '_', r == '.':
			b.WriteRune(r)
		case r == ' ' || r == '/' || r == '\\':
			b.WriteByte('-')
		default:
			// drop control/unsafe chars
		}
		if b.Len() >= 64 {
			break
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "opencl:unknown"
	}
	return out
}
