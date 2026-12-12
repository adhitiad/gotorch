package linalg

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	maxInt64Value = int64(^uint64(0) >> 1)
	maxIntValue   = int64(^uint(0) >> 1)
)

// readDense membaca tensor dengan rank minimal minRank sebagai data float64
// row-major beserta dtype dan dimensinya. Tensor tidak diubah.
func readDense(t *tensor.Tensor, minRank int) ([]float64, dtype.DType, []int64, error) {
	if t == nil {
		return nil, dtype.Invalid, nil, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	if len(dims) < minRank {
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: expected rank >= %d, got %d", errs.ErrInvalidShape, minRank, len(dims))
	}
	switch meta.DType() {
	case dtype.Float32:
		v, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(x)
		}
		return out, meta.DType(), dims, nil
	case dtype.Float64:
		v, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, nil, err
		}
		return v, meta.DType(), dims, nil
	default:
		return nil, dtype.Invalid, nil, fmt.Errorf("%w: linalg currently supports float32/float64, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
}

// ensureFinite menolak NaN/Inf agar keputusan pivot dan konvergensi numerik
// tidak menjadi tidak bermakna.
func ensureFinite(values []float64, name string) error {
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: %s contains a non-finite value at index %d", errs.ErrInvalidArgument, name, i)
		}
	}
	return nil
}

// relativeTolerance mengembalikan toleransi relatif sesuai presisi dtype input.
func relativeTolerance(dt dtype.DType) float64 {
	if dt == dtype.Float32 {
		return 1e-6
	}
	return 1e-12
}

// productOf mengalikan dimensi dengan pemeriksaan overflow sebelum alokasi.
func productOf(dims []int64) (int, error) {
	total := int64(1)
	for _, d := range dims {
		if d < 0 {
			return 0, fmt.Errorf("%w: negative dimension %d", errs.ErrInvalidShape, d)
		}
		if d == 0 {
			total = 0
			continue
		}
		if total > maxInt64Value/d {
			return 0, errs.ErrShapeOverflow
		}
		total *= d
	}
	if total > maxIntValue {
		return 0, errs.ErrShapeOverflow
	}
	return int(total), nil
}

// rowMajorStrides menghitung stride row-major untuk dimensi yang diberikan.
func rowMajorStrides(dims []int64) []int64 {
	strides := make([]int64, len(dims))
	stride := int64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= dims[i]
	}
	return strides
}

// coordsFromFlat mengubah indeks flat menjadi koordinat multi-dimensi.
func coordsFromFlat(flat int64, dims, strides []int64) []int64 {
	coords := make([]int64, len(dims))
	for i, d := range dims {
		if d == 0 {
			continue
		}
		coords[i] = flat / strides[i]
		flat -= coords[i] * strides[i]
	}
	return coords
}

// broadcastDimensions menggabungkan dua batch shape dengan aturan broadcast
// ala NumPy (right-aligned, dimensi 1 diperluas).
func broadcastDimensions(left, right []int64) ([]int64, error) {
	n := len(left)
	if len(right) > n {
		n = len(right)
	}
	out := make([]int64, n)
	for i := 0; i < n; i++ {
		l, r := int64(1), int64(1)
		if j := i - (n - len(left)); j >= 0 {
			l = left[j]
		}
		if j := i - (n - len(right)); j >= 0 {
			r = right[j]
		}
		switch {
		case l == r || l == 1:
			out[i] = r
		case r == 1:
			out[i] = l
		default:
			return nil, fmt.Errorf("%w: incompatible batch dimensions %d and %d", errs.ErrInvalidShape, l, r)
		}
	}
	return out, nil
}

// batchOffset memetakan koordinat batch output ke offset elemen batch target.
func batchOffset(coords, outBatch, targetBatch, targetStrides []int64) int64 {
	offset := int64(0)
	shift := len(outBatch) - len(targetBatch)
	for i, dim := range targetBatch {
		if dim == 1 {
			continue
		}
		offset += coords[i+shift] * targetStrides[i]
	}
	return offset
}

// tensorFromFloat64 membangun tensor dtype tertentu dari nilai float64 dan
// dimensi eksplisit, mempertahankan rank asli.
func tensorFromFloat64(dt dtype.DType, values []float64, dims ...int64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return tensor.From(out, dims...)
	case dtype.Float64:
		return tensor.From(values, dims...)
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

// maxAbs mengembalikan magnitudo terbesar dari values.
func maxAbs(values []float64) float64 {
	scale := 0.0
	for _, v := range values {
		if av := math.Abs(v); av > scale {
			scale = av
		}
	}
	return scale
}

// scaledByPowerOfTwo mengembalikan salinan values yang diskalakan
// dengan 2^-exp sehingga magnitudo maksimum berada di [0.5, 1), beserta
// exp. Penskalaan pangkat-dua eksak untuk nilai normal (hanya dapat
// underflow untuk entri yang jauh di bawah maksimum, tak terpisahkan
// secara relatif). SVD sisi-satu Jacobi dan Eigen Jacobi mengkuadratkan
// entri secara mentah; tanpa penskalaan ini kuadrat overflow ke +Inf
// untuk entri >= ~1e154 dan menghasilkan konvergensi/penilaian yang
// salah secara senyap. Pemanggil mengembalikan skala pada hasil akhir
// dengan math.Ldexp(value, exp).
func scaledByPowerOfTwo(values []float64) ([]float64, int) {
	max := maxAbs(values)
	out := make([]float64, len(values))
	if max == 0 || math.IsInf(max, 0) || math.IsNaN(max) {
		copy(out, values)
		return out, 0
	}
	_, exp := math.Frexp(max)
	for i, v := range values {
		out[i] = math.Ldexp(v, -exp)
	}
	return out, exp
}

// frobenius menghitung norma Frobenius dari values dengan penskalaan
// gaya BLAS dnrm2 agar kuadrat antara tidak overflow untuk nilai finite
// besar. NaN mendominasi Inf, sesuai jalur NormL2.
func frobenius(values []float64) float64 {
	return scaledNorm(values)
}

// scaledNorm menghitung norma Euclidean dengan skala maksimum terlebih
// dahulu: setiap kuadrat terpilah berada di [0,1] sehingga jumlah tidak
// overflow untuk input finite seberapa pun besarnya.
func scaledNorm(values []float64) float64 {
	scale := 0.0
	ssq := 1.0
	hasNaN, hasInf := false, false
	for _, v := range values {
		if math.IsNaN(v) {
			hasNaN = true
			continue
		}
		ax := math.Abs(v)
		if math.IsInf(ax, 0) {
			hasInf = true
			continue
		}
		if ax != 0 {
			if scale < ax {
				ssq = 1 + ssq*(scale/ax)*(scale/ax)
				scale = ax
			} else {
				ssq += (ax / scale) * (ax / scale)
			}
		}
	}
	switch {
	case hasNaN:
		return math.NaN()
	case hasInf:
		return math.Inf(1)
	case scale == 0:
		return 0
	default:
		return scale * math.Sqrt(ssq)
	}
}

// normalizeSegment menormalisasi v[start:] menjadi vektor satuan di
// tempat dengan penskalaan bertahap (bagi skala maksimum, lalu bagi
// akar jumlah kuadrat terpilah) sehingga tidak ada kuadrat antara yang
// overflow. Mengembalikan false bila segmen seluruhnya nol.
func normalizeSegment(v []float64, start int) bool {
	scale := 0.0
	for i := start; i < len(v); i++ {
		if ax := math.Abs(v[i]); ax > scale {
			scale = ax
		}
	}
	if scale == 0 {
		return false
	}
	ssq := 0.0
	for i := start; i < len(v); i++ {
		v[i] /= scale
		ssq += v[i] * v[i]
	}
	root := math.Sqrt(ssq)
	for i := start; i < len(v); i++ {
		v[i] /= root
	}
	return true
}

// checkedAllocCount menghitung jumlah elemen []float64 untuk dims dan
// menolak alokasi yang byte-nya melampaui batas backing store kanonik,
// sebelum slice dibuat. Ini mencegah panic OOM dari produk dimensi
// yang dinyatakan tensor input kecil (mis. m*n dengan n=2).
func checkedAllocCount(dims []int64, elemBytes int64) (int, error) {
	total, err := productOf(dims)
	if err != nil {
		return 0, err
	}
	if elemBytes > 0 && int64(total) > storage.MaxAllocationBytes/elemBytes {
		return 0, fmt.Errorf("%w: allocation of %d elements (%d bytes each) exceeds limit %d bytes", errs.ErrResourceExhausted, total, elemBytes, storage.MaxAllocationBytes)
	}
	return total, nil
}
