package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// simdMinOutputElements mencerminkan ambang elemen minimum kernel SIMD
// compute (simdMinElements): di bawah ambang ini backend SIMD sendiri
// menolak invokasi konkret dan jatuh ke reference.
const simdMinOutputElements = 32

// blasMinMatMulWork adalah pekerjaan matmul minimum (M*N*K FMA) sebelum
// selector compiled mengklaim BLAS. Di bawah ambang ini biaya staging
// (salinan input/output per panggilan) plus overhead panggilan dan sinkronisasi
// thread mendominasi pada ukuran kecil/berapa pun; ambang adalah heuristik
// konservatif (64^3/8) yang dapat direvisi oleh benchmark OpenBLAS CI.
const blasMinMatMulWork = 32768

// simdMinMatMulMAC adalah pekerjaan matmul minimum (M*N*K FMA) sebelum
// selector compiled mengklaim SIMD untuk matmul rank-2. Dari pengukuran
// T49.2 §10 (Windows AMD64, Ryzen 5 5600G, GOEXPERIMENT=simd): kernel SIMD
// kontigu lebih lambat dari Pure Go s.d. n=128 dan baru seri-imbal pada
// f32 n=256 (= 16.777.216 MAC). Di bawah ambang ini SIMD tidak dipilih;
// fallback Reference selalu tersedia. Transposed-B punya gerbang sendiri di
// backend compute (MAC >=262K && k >=128).
const simdMinMatMulMAC = 16 * 1024 * 1024

// BackendPreference is the preferred backend kind for execution. Lower values
// are preferred first. The default order is Reference -> SIMD -> BLAS.
type BackendPreference []compute.BackendKind

// DefaultBackendPreference returns the default backend preference order.
func DefaultBackendPreference() BackendPreference {
	return BackendPreference{
		compute.BackendReference,
		compute.BackendSIMD,
		compute.BackendBLAS,
	}
}

// KernelSelector selects the optimal backend kernel for each operation based
// on documented coverage, runtime CPU features, and (during planning) the
// actual output shape. It is stateless and safe for concurrent calls after
// construction.
type KernelSelector struct {
	preference  BackendPreference
	cpuFeatures compute.CPUFeatures
}

// NewKernelSelector creates a kernel selector with the given backend preference
// and snapshots the current CPU capabilities for SIMD eligibility. A nil or
// empty preference uses DefaultBackendPreference.
func NewKernelSelector(preference BackendPreference) *KernelSelector {
	if len(preference) == 0 {
		preference = DefaultBackendPreference()
	}
	return &KernelSelector{
		preference:  preference,
		cpuFeatures: compute.DetectCPUFeatures(),
	}
}

// simdFeaturesAvailable melaporkan apakah CPU proses saat ini memiliki
// instruksi dasar yang dibutuhkan backend SIMD untuk dieksekusi dengan aman:
// amd64: Initialized + AVX2; arm64: Initialized + ASIMD.
func (s *KernelSelector) simdFeaturesAvailable() bool {
	switch s.cpuFeatures.Architecture {
	case "amd64":
		return s.cpuFeatures.Initialized && s.cpuFeatures.AVX2
	case "arm64":
		return s.cpuFeatures.Initialized && s.cpuFeatures.ASIMD
	default:
		return false
	}
}

// Select selects the best backend for the given kernel spec and device placement.
// It returns the first supported backend in preference order whose documented
// coverage matches the operation's dtype/layout and the target device. This
// representative selection has no concrete output shape; planning uses
// selectForInvocation with the actual shape instead.
func (s *KernelSelector) Select(spec compute.KernelSpec, device accelerator.Device) (compute.BackendKind, error) {
	return s.selectBackend(spec, device, nil, nil, false)
}

// selectForInvocation selects using the actual output and input shapes of
// the planned step, so shape-gated backends (SIMD minimum elements, BLAS
// minimum matmul work) are only claimed when the concrete invocation can
// actually run on them profitably.
func (s *KernelSelector) selectForInvocation(spec compute.KernelSpec, device accelerator.Device, outShape []int64, inShapes [][]int64) (compute.BackendKind, error) {
	return s.selectBackend(spec, device, outShape, inShapes, true)
}

func (s *KernelSelector) selectBackend(spec compute.KernelSpec, device accelerator.Device, outShape []int64, inShapes [][]int64, shapeKnown bool) (compute.BackendKind, error) {
	if err := spec.Validate(); err != nil {
		return compute.BackendInvalid, err
	}
	for _, bk := range s.preference {
		if !bk.Valid() {
			continue
		}
		if s.supports(bk, spec, device, outShape, inShapes, shapeKnown) {
			return bk, nil
		}
	}
	return compute.BackendInvalid, fmt.Errorf("%w: no backend supports op=%q dtype=%v layout=%v on device=%v", errs.ErrUnsupportedBackend, spec.Operation, spec.DType, spec.Layout, device)
}

// supports reports whether backend bk can execute invocations of the given
// spec on the target device, based on documented coverage only:
//
//   - Reference: coverage-matrix Reference entries for compute ops (this
//     includes all fused ops), plus registered graph markers
//     (placeholder/constant/output) which execute as passthroughs without a
//     compute kernel.
//   - SIMD: hanya kombinasi yang dideklarasikan coverage (float32/float64
//     contiguous; daftar op mengikuti compute.DefaultCPUCoverage), ditambah
//     gerbang fitur CPU (amd64: AVX2; arm64: ASIMD) dan ambang ukuran output
//     konkret saat shape diketahui.
//   - BLAS: only coverage-declared combinations (currently float32/float64
//     rank-2 matmul).
//
// Actual kernel dispatch still revalidates concrete shapes and storage.
func (s *KernelSelector) supports(bk compute.BackendKind, spec compute.KernelSpec, device accelerator.Device, outShape []int64, inShapes [][]int64, shapeKnown bool) bool {
	// GPU backend only available for non-CPU devices with gotorch_gpu build tag
	if bk == gpuBackendKind() {
		return device.Kind != accelerator.DeviceKindCPU &&
			(spec.DType == dtype.Float32 || spec.DType == dtype.Float64)
	}
	// Zero device (invalid) defaults to CPU for backward compatibility
	isCPU := device.Kind == accelerator.DeviceKindCPU || !device.Kind.Valid()
	if !isCPU {
		return false
	}
	op := OpType(spec.Operation)
	entry, declared := kernelCoverageMatrix.Lookup(spec.Operation, spec.DType, spec.Layout, bk)
	switch bk {
	case compute.BackendReference:
		if isGraphMarkerOp(op) {
			_, ok := LookupOpSchema(op)
			return ok
		}
		return declared && entry.Status == compute.CoverageCPUReference
	case compute.BackendSIMD:
		if !declared || entry.Status < compute.CoverageCPUExperimental {
			return false
		}
		// Gerbang fitur CPU: SIMD hanya layak bila proses host memiliki
		// instruksi dasar yang dibutuhkan (amd64: AVX2; arm64: ASIMD).
		// Ini memastikan selector tidak pernah menamai SIMD pada platform
		// yang tidak mendukungnya, meski coverage statik menyatakan dukungannya.
		if !s.simdFeaturesAvailable() {
			return false
		}
		if shapeKnown {
			if !outputNumelAtLeast(outShape, simdMinOutputElements) {
				return false
			}
			// Ambang matmul rank-2 dari pengukuran (lihat simdMinMatMulMAC):
			// di bawahnya SIMD terukur lebih lambat dari Pure Go.
			if OpType(spec.Operation) == OpMatMul && len(outShape) == 2 &&
				len(inShapes) > 0 && len(inShapes[0]) >= 1 {
				workDims := []int64{outShape[0], outShape[1], inShapes[0][len(inShapes[0])-1]}
				if !productAtLeast(workDims, simdMinMatMulMAC) {
					return false
				}
			}
			return true
		}
		return true
	case compute.BackendBLAS:
		if !declared || entry.Status < compute.CoverageCPUExperimental {
			return false
		}
		// Backend BLAS saat ini hanya mengimplementasikan matmul rank-2;
		// matmul batched jatuh ke reference pada dispatch.
		if shapeKnown && len(outShape) != 2 {
			return false
		}
		// Gerbang biaya end-to-end: staging + panggilan hanya terbayar di
		// atas pekerjaan matmul minimum.
		if shapeKnown && len(inShapes) > 0 && len(inShapes[0]) >= 1 && len(outShape) == 2 {
			workDims := []int64{outShape[0], outShape[1], inShapes[0][len(inShapes[0])-1]}
			if !productAtLeast(workDims, blasMinMatMulWork) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func isGraphMarkerOp(op OpType) bool {
	switch op {
	case OpPlaceholder, OpConstant, OpOutput:
		return true
	default:
		return false
	}
}

// productAtLeast melaporkan apakah hasil kali dims mencapai minimum,
// berhenti begitu ambang terlampaui (tanpa overflow).
func productAtLeast(dims []int64, min int64) bool {
	product := int64(1)
	for _, d := range dims {
		if d <= 0 {
			return false
		}
		if product > min/d {
			return true
		}
		product *= d
	}
	return product >= min
}

// outputNumelAtLeast melaporkan apakah numel shape mencapai minimum,
// berhenti begitu ambang terlampaui (tanpa overflow).
func outputNumelAtLeast(shape []int64, min int64) bool {
	if len(shape) == 0 {
		return 1 >= min
	}
	numel := int64(1)
	for _, d := range shape {
		if d == 0 {
			return 0 >= min
		}
		if d < 0 {
			return false
		}
		if numel > min/d {
			return true
		}
		numel *= d
	}
	return numel >= min
}
