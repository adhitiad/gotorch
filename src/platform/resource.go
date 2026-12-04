package platform

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// ResourceSnapshot adalah snapshot resource runtime yang dapat digunakan untuk
// keputusan fallback/offload. Nilai adalah best-effort dari OS saat pemanggilan.
type ResourceSnapshot struct {
	CPULogicalCores int    `json:"cpu_logical_cores"`
	RAMTotalBytes   int64  `json:"ram_total_bytes"`
	RAMFreeBytes    int64  `json:"ram_free_bytes"`
	DiskFreeBytes   int64  `json:"disk_free_bytes"`
	DiskPath        string `json:"disk_path,omitempty"`
}

// DetectResources mengembalikan snapshot resource runtime. diskPath kosong
// memakai path kerja saat ini. Kesalahan pengukuran disk/RAM dikembalikan
// secara eksplisit.
func DetectResources(diskPath string) (ResourceSnapshot, error) {
	if diskPath == "" {
		diskPath = "."
	}
	snap, err := detectResources(diskPath)
	if err != nil {
		return ResourceSnapshot{}, err
	}
	if snap.CPULogicalCores <= 0 {
		return ResourceSnapshot{}, fmt.Errorf("%w: invalid cpu logical cores %d", errs.ErrInvalidState, snap.CPULogicalCores)
	}
	if snap.RAMTotalBytes < 0 || snap.RAMFreeBytes < 0 || snap.DiskFreeBytes < 0 {
		return ResourceSnapshot{}, fmt.Errorf("%w: negative resource value", errs.ErrInvalidState)
	}
	snap.DiskPath = diskPath
	return snap, nil
}

// ExecutionTargetKind adalah target eksekusi yang diminta/dipilih.
type ExecutionTargetKind string

const (
	TargetAccelerator ExecutionTargetKind = "accelerator"
	TargetCPU         ExecutionTargetKind = "cpu"
)

// FallbackReason menjelaskan alasan fallback secara eksplisit.
type FallbackReason string

const (
	FallbackNone                   FallbackReason = ""
	FallbackAcceleratorUnavailable FallbackReason = "accelerator_unavailable"
	FallbackAcceleratorUnsupported FallbackReason = "accelerator_unsupported"
	FallbackPolicy                 FallbackReason = "policy"
)

// ExecutionTargetPolicy mendefinisikan kontrak pemilihan target eksekusi.
// Accelerator dipilih hanya jika tersedia dan didukung; jika tidak, fallback
// ke CPU dengan alasan eksplisit.
type ExecutionTargetPolicy struct {
	PreferAccelerator bool
	AllowCPUFallback  bool
}

// ExecutionTargetDecision adalah hasil pemilihan target yang dapat diaudit.
type ExecutionTargetDecision struct {
	Requested ExecutionTargetKind `json:"requested"`
	Selected  ExecutionTargetKind `json:"selected"`
	Fallback  bool                `json:"fallback"`
	Reason    FallbackReason      `json:"reason,omitempty"`
}

// Resolve memilih target eksekusi berdasarkan ketersediaan accelerator.
func (p ExecutionTargetPolicy) Resolve(acceleratorAvailable, acceleratorSupported bool) (ExecutionTargetDecision, error) {
	requested := TargetCPU
	if p.PreferAccelerator {
		requested = TargetAccelerator
	}
	if !p.PreferAccelerator {
		return ExecutionTargetDecision{Requested: requested, Selected: TargetCPU}, nil
	}
	if acceleratorAvailable && acceleratorSupported {
		return ExecutionTargetDecision{Requested: requested, Selected: TargetAccelerator}, nil
	}
	reason := FallbackAcceleratorUnavailable
	if acceleratorAvailable && !acceleratorSupported {
		reason = FallbackAcceleratorUnsupported
	}
	if !p.AllowCPUFallback {
		return ExecutionTargetDecision{Requested: requested, Selected: TargetAccelerator, Fallback: false, Reason: reason},
			fmt.Errorf("%w: accelerator unavailable/unsupported and CPU fallback disabled (%s)", errs.ErrUnsupportedBackend, reason)
	}
	return ExecutionTargetDecision{Requested: requested, Selected: TargetCPU, Fallback: true, Reason: reason}, nil
}
