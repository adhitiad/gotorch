package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// scaledScaleProductFloat32 menghitung acc * scaleA * scaleB sebagai
// float32 tanpa pernah membentuk produk skala mentah: skala
// terdekomposisi menjadi mantissa x 2^eksponen (Frexp) sehingga
// produk skala 1e40 tidak overflow ke +Inf pada float32 sebelum
// pembatalan dengan acc == 0 (regresi B7: 0 * Inf = NaN).
func scaledScaleProductFloat32(acc, scaleA, scaleB float64) float32 {
	if acc == 0 {
		return 0
	}
	mA, eA := math.Frexp(scaleA)
	mB, eB := math.Frexp(scaleB)
	return float32(math.Ldexp(acc*(mA*mB), eA+eB))
}

// kernelChannelParams mengembalikan skala dan titik-nol per saluran untuk
// kernel matmul. Untuk per_tensor, mengembalikan slice yang diisi dengan
// satu nilai yang sama. Untuk per_channel, panjang Scales/ZeroPoints
// wajib sama dengan numChannels (Validate generik hanya memeriksa
// non-kosong dan selaras, bukan kesesuaian terhadap bentuk tensor).
// Skema none/per_block ditolak eksplisit alih-alih diam-diam memakai
// skala 1.0 atau mem-panic pada indeks di luar rentang.
func kernelChannelParams(params QuantParams, numChannels int64, what string) ([]float64, []int64, error) {
	switch params.Scheme {
	case SchemePerTensor:
		scales := make([]float64, numChannels)
		zps := make([]int64, numChannels)
		for i := int64(0); i < numChannels; i++ {
			scales[i] = params.Scales[0]
			zps[i] = params.ZeroPoints[0]
		}
		return scales, zps, nil
	case SchemePerChannel:
		if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
			return nil, nil, fmt.Errorf("%w: quantized matmul operand %s per_channel scales/zero points %d/%d != channels %d",
				errs.ErrInvalidArgument, what, len(params.Scales), len(params.ZeroPoints), numChannels)
		}
		return params.Scales, params.ZeroPoints, nil
	default:
		return nil, nil, fmt.Errorf("%w: quantized matmul operand %s scheme %q is not supported (want per_tensor or per_channel)",
			errs.ErrUnsupportedOperation, what, params.Scheme)
	}
}

// dotInt8Scalar menghitung Σ a[i]*b[i] secara eksak dalam int64, dipakai
// kernel QuantizedMatMul setelah reformulasi zero-point (lihat kernels.go).
// Percobaan kernel SIMD int8 (archsimd Int16x16 pmaddwd) terukur lebih lambat
// daripada jalur skalar ini pada 64x64x64 (~553 us vs ~319 us) karena overhead
// per-dot, sehingga tidak dipertahankan; bukti tercatat di audit T49.1.
func dotInt8Scalar(a, b []int8) int64 {
	var acc int64
	for i := range a {
		acc += int64(a[i]) * int64(b[i])
	}
	return acc
}
