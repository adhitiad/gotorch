package opencl

import "context"

// ExecutionStatus menjelaskan status backend OpenCL secara jujur.
// "detected/probed" berarti runtime/device terlihat oleh probe; ini bukan
// bukti alokasi/transfer/kernel hardware yang dapat dieksekusi GoTorch.
type ExecutionStatus string

const (
	ExecutionStatusUnavailable ExecutionStatus = "unavailable"
	ExecutionStatusProbed      ExecutionStatus = "detected_probed"
	ExecutionStatusExecutable  ExecutionStatus = "executable_hardware_backend"
)

// Diagnostic adalah snapshot diagnostik OpenCL.
type Diagnostic struct {
	RuntimeDetected bool            `json:"runtime_detected"`
	ProbedDevices   int             `json:"probed_devices"`
	Execution       ExecutionStatus `json:"execution"`
	Note            string          `json:"note"`
}

// Diagnose melaporkan status probe/runtime OpenCL tanpa mengklaim eksekusi.
func Diagnose(ctx context.Context) (Diagnostic, error) {
	d := Diagnostic{Execution: ExecutionStatusUnavailable, Note: "OpenCL execution backend not implemented; probing only"}
	d.RuntimeDetected = RuntimeDetected()
	devs, err := DiscoverProbed(ctx)
	if err != nil {
		return d, err
	}
	d.ProbedDevices = len(devs)
	if d.RuntimeDetected || d.ProbedDevices > 0 {
		d.Execution = ExecutionStatusProbed
	}
	return d, nil
}
