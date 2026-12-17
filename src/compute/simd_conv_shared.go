//go:build goexperiment.simd && (amd64 || arm64)

package compute

// Helper bersama kernel conv2d SIMD (amd64 dan arm64).

// clampRange mengembalikan batas [lo, hi) yang valid untuk lebar output.
func clampRange(lo, hi, width int64) (int64, int64) {
	if lo < 0 {
		lo = 0
	}
	if lo > width {
		lo = width
	}
	if hi > width {
		hi = width
	}
	if hi < lo {
		hi = lo
	}
	return lo, hi
}

// convRowCoords mendekomposisi indeks baris output menjadi (n, oc, ho).
func convRowCoords(row int64, outDims []int64) (n, oc, ho int64) {
	ho = row % outDims[2]
	rem := row / outDims[2]
	oc = rem % outDims[1]
	n = rem / outDims[1]
	return n, oc, ho
}

// convVectorRange mengembalikan rentang wo yang seluruh akses x-nya berada di
// dalam batas untuk tap kw tertentu.
func convVectorRange(outW, xW, pad, kw int64) (int64, int64) {
	return clampRange(pad-kw, xW+pad-kw, outW)
}
