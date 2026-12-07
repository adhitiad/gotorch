package inference

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// ExecutionClass memisahkan kelas eksekusi untuk diagnostik.
type ExecutionClass string

const (
	ExecutionClassCPUReference ExecutionClass = "cpu_reference"
	ExecutionClassCPUSIMD      ExecutionClass = "cpu_simd"
	ExecutionClassCPUBLAS      ExecutionClass = "cpu_blas"
	ExecutionClassGPUReference ExecutionClass = "gpu_reference"
	ExecutionClassRealDevice   ExecutionClass = "real_device"
	ExecutionClassUnknown      ExecutionClass = "unknown"
)

// BackendDiagnostics adalah deskripsi backend yang tidak mengklaim akselerasi
// hardware kecuali kelasnya benar-benar real_device.
type BackendDiagnostics struct {
	Name                string              `json:"name"`
	Kind                compute.BackendKind `json:"kind"`
	Class               ExecutionClass      `json:"class"`
	HardwareAccelerated bool                `json:"hardware_accelerated"`
}

// ClassifyBackend memetakan backend ke kelas diagnostik.
// Nama "gpu-reference" adalah referensi host-memory, bukan hardware nyata.
func ClassifyBackend(b compute.Backend) BackendDiagnostics {
	if b == nil {
		return BackendDiagnostics{Class: ExecutionClassUnknown}
	}
	name := b.Name()
	kind := b.Kind()
	switch {
	case kind == compute.BackendReference:
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassCPUReference}
	case kind == compute.BackendSIMD:
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassCPUSIMD}
	case kind == compute.BackendBLAS:
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassCPUBLAS}
	case strings.Contains(strings.ToLower(name), "gpu-reference"):
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassGPUReference}
	case strings.Contains(strings.ToLower(name), "cuda"),
		strings.Contains(strings.ToLower(name), "metal"),
		strings.Contains(strings.ToLower(name), "directml"),
		strings.Contains(strings.ToLower(name), "opencl"):
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassRealDevice, HardwareAccelerated: true}
	default:
		return BackendDiagnostics{Name: name, Kind: kind, Class: ExecutionClassUnknown}
	}
}

// BackendPolicy mendefinisikan pilihan backend serving dan fallback eksplisit.
type BackendPolicy struct {
	Preferred     compute.BackendKind
	AllowFallback bool
	// UnsupportedOps adalah daftar operasi yang dilarang untuk policy ini.
	UnsupportedOps []string
}

// CheckOperation menolak operasi yang dideklarasikan unsupported.
func (p BackendPolicy) CheckOperation(operation string) error {
	for _, op := range p.UnsupportedOps {
		if strings.EqualFold(strings.TrimSpace(op), operation) {
			return fmt.Errorf("%w: operation %q is unsupported by backend policy", errs.ErrUnsupportedOperation, operation)
		}
	}
	return nil
}

// BackendDecision mencatat keputusan backend yang dapat diaudit.
type BackendDecision struct {
	Requested     compute.BackendKind
	Selected      compute.BackendKind
	Fallback      bool
	FallbackCause string
	Diagnostics   BackendDiagnostics
}

// ResolveBackend memilih backend dari kandidat sesuai policy.
// Tidak mengklaim akselerasi hardware; hanya memilih implementasi yang tersedia.
func ResolveBackend(policy BackendPolicy, candidates []compute.Backend) (compute.Backend, BackendDecision, error) {
	if len(candidates) == 0 {
		return nil, BackendDecision{Requested: policy.Preferred}, fmt.Errorf("%w: no backend candidates", errs.ErrUnsupportedBackend)
	}
	if policy.Preferred == compute.BackendInvalid {
		policy.Preferred = compute.BackendReference
	}
	for _, c := range candidates {
		if c != nil && c.Kind() == policy.Preferred {
			return c, BackendDecision{Requested: policy.Preferred, Selected: c.Kind(), Diagnostics: ClassifyBackend(c)}, nil
		}
	}
	if !policy.AllowFallback {
		return nil, BackendDecision{Requested: policy.Preferred}, fmt.Errorf("%w: preferred backend %v unavailable", errs.ErrUnsupportedBackend, policy.Preferred)
	}
	for _, c := range candidates {
		if c != nil && c.Kind() == compute.BackendReference {
			return c, BackendDecision{Requested: policy.Preferred, Selected: c.Kind(), Fallback: true, FallbackCause: "preferred unavailable; using reference", Diagnostics: ClassifyBackend(c)}, nil
		}
	}
	for _, c := range candidates {
		if c != nil {
			return c, BackendDecision{Requested: policy.Preferred, Selected: c.Kind(), Fallback: true, FallbackCause: "preferred/reference unavailable; using first candidate", Diagnostics: ClassifyBackend(c)}, nil
		}
	}
	return nil, BackendDecision{Requested: policy.Preferred}, fmt.Errorf("%w: no usable backend", errs.ErrUnsupportedBackend)
}

// ResolveBackendForOperation seperti ResolveBackend tetapi memvalidasi operasi
// terhadap daftar unsupported sebelum memilih backend.
func ResolveBackendForOperation(policy BackendPolicy, candidates []compute.Backend, operation string) (compute.Backend, BackendDecision, error) {
	if err := policy.CheckOperation(operation); err != nil {
		return nil, BackendDecision{Requested: policy.Preferred}, err
	}
	return ResolveBackend(policy, candidates)
}
