package quantization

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
