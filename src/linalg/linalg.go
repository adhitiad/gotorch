package linalg

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// VectorNormKind memilih norma vektor yang didukung.
type VectorNormKind string

const (
	NormL1  VectorNormKind = "l1"
	NormL2  VectorNormKind = "l2"
	NormInf VectorNormKind = "inf"
)

// Dot menghitung dot product dua vektor rank-1 dengan dtype dan panjang sama.
// Hasil dikembalikan sebagai scalar tensor dtype yang sama.
func Dot(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	av, dt, n, err := readVector(a)
	if err != nil {
		return nil, err
	}
	bv, dtB, nB, err := readVector(b)
	if err != nil {
		return nil, err
	}
	if dt != dtB || n != nB {
		return nil, fmt.Errorf("%w: dot requires same dtype and length", errs.ErrInvalidShape)
	}
	var sum float64
	for i := range av {
		sum += av[i] * bv[i]
	}
	return scalarFromFloat64(dt, sum)
}

// Norm menghitung norma vektor rank-1. Norm kosong tidak didukung.
func Norm(x *tensor.Tensor, kind VectorNormKind) (*tensor.Tensor, error) {
	v, dt, n, err := readVector(x)
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: norm of empty vector", errs.ErrInvalidArgument)
	}
	var out float64
	switch kind {
	case NormL1:
		for _, x := range v {
			out += math.Abs(x)
		}
	case NormL2:
		// Algoritma berskala (gaya BLAS dnrm2): hindari overflow/
		// underflow kuadrat antara untuk nilai finite ekstrem.
		scale := 0.0
		ssq := 1.0
		hasNaN, hasInf := false, false
		for _, x := range v {
			if math.IsNaN(x) {
				hasNaN = true
				continue
			}
			ax := math.Abs(x)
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
			out = math.NaN()
		case hasInf:
			out = math.Inf(1)
		case scale == 0:
			out = 0
		default:
			out = scale * math.Sqrt(ssq)
		}
	case NormInf:
		out = 0
		hasNaN := false
		for _, x := range v {
			if math.IsNaN(x) {
				hasNaN = true
				continue
			}
			ax := math.Abs(x)
			if ax > out {
				out = ax
			}
		}
		if hasNaN {
			out = math.NaN()
		}
	default:
		return nil, fmt.Errorf("%w: unsupported norm kind %q", errs.ErrInvalidArgument, kind)
	}
	return scalarFromFloat64(dt, out)
}

// Outer menghitung outer product dua vektor rank-1 dan mengembalikan matriks
// rank-2 [m,n]. Dtype harus sama (float32/float64).
func Outer(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	av, dtA, m, err := readVector(a)
	if err != nil {
		return nil, err
	}
	bv, dtB, n, err := readVector(b)
	if err != nil {
		return nil, err
	}
	if dtA != dtB {
		return nil, fmt.Errorf("%w: outer requires same dtype", errs.ErrInvalidShape)
	}
	total, err := checkedAllocCount([]int64{int64(m), int64(n)}, 8)
	if err != nil {
		return nil, err
	}
	out := make([]float64, total)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			out[i*n+j] = av[i] * bv[j]
		}
	}
	return matrixFromFloat64(dtA, out, int64(m), int64(n))
}

func readVector(t *tensor.Tensor) ([]float64, dtype.DType, int, error) {
	if t == nil {
		return nil, dtype.Invalid, 0, errs.ErrInvalidArgument
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, 0, err
	}
	if meta.Shape().Rank() != 1 {
		return nil, dtype.Invalid, 0, fmt.Errorf("%w: expected rank-1 vector", errs.ErrInvalidShape)
	}
	n, err := meta.Numel()
	if err != nil {
		return nil, dtype.Invalid, 0, err
	}
	switch meta.DType() {
	case dtype.Float32:
		v, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, 0, err
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(x)
		}
		return out, meta.DType(), int(n), nil
	case dtype.Float64:
		v, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, 0, err
		}
		return v, meta.DType(), int(n), nil
	default:
		return nil, dtype.Invalid, 0, fmt.Errorf("%w: linalg currently supports float32/float64, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
}

func scalarFromFloat64(dt dtype.DType, v float64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		return tensor.From([]float32{float32(v)})
	case dtype.Float64:
		return tensor.From([]float64{v})
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

func matrixFromFloat64(dt dtype.DType, values []float64, rows, cols int64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return tensor.From(out, rows, cols)
	case dtype.Float64:
		return tensor.From(values, rows, cols)
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}

// MatMul menghitung perkalian matriks untuk rank >= 2. Dua dimensi terakhir
// adalah [m,k] x [k,n] -> [m,n]; dimensi batch di depannya mengikuti aturan
// broadcast NumPy (right-aligned, dimensi 1 diperluas).
func MatMul(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	av, adt, aDims, err := readDense(a, 2)
	if err != nil {
		return nil, err
	}
	bv, bdt, bDims, err := readDense(b, 2)
	if err != nil {
		return nil, err
	}
	if adt != bdt {
		return nil, fmt.Errorf("%w: matmul requires same dtype", errs.ErrInvalidShape)
	}
	if err := ensureFinite(av, "matmul left operand"); err != nil {
		return nil, err
	}
	if err := ensureFinite(bv, "matmul right operand"); err != nil {
		return nil, err
	}
	m, k := aDims[len(aDims)-2], aDims[len(aDims)-1]
	k2, n := bDims[len(bDims)-2], bDims[len(bDims)-1]
	if k != k2 {
		return nil, fmt.Errorf("%w: matmul inner dimensions mismatch: %d and %d", errs.ErrInvalidShape, k, k2)
	}
	outBatch, err := broadcastDimensions(aDims[:len(aDims)-2], bDims[:len(bDims)-2])
	if err != nil {
		return nil, err
	}
	outDims := append(append([]int64(nil), outBatch...), m, n)
	// Output broadcast dapat jauh melampaui kedua input yang sudah
	// termaterialisasi; batasi dengan budget alokasi kanonik yang sama
	// seperti Outer/Diag sebelum membuat slice kerja float64.
	total, err := checkedAllocCount(outDims, 8)
	if err != nil {
		return nil, err
	}
	out := make([]float64, total)
	batchCount, err := productOf(outBatch)
	if err != nil {
		return nil, err
	}
	aBatch, bBatch := aDims[:len(aDims)-2], bDims[:len(bDims)-2]
	aStrides, bStrides := rowMajorStrides(aBatch), rowMajorStrides(bBatch)
	outStrides := rowMajorStrides(outBatch)
	for flat := 0; flat < batchCount; flat++ {
		coords := coordsFromFlat(int64(flat), outBatch, outStrides)
		aOff := batchOffset(coords, outBatch, aBatch, aStrides) * m * k
		bOff := batchOffset(coords, outBatch, bBatch, bStrides) * k * n
		outOff := int64(flat) * m * n
		for i := int64(0); i < m; i++ {
			for kk := int64(0); kk < k; kk++ {
				aik := av[aOff+i*k+kk]
				if aik == 0 {
					continue
				}
				for j := int64(0); j < n; j++ {
					out[outOff+i*n+j] += aik * bv[bOff+kk*n+j]
				}
			}
		}
	}
	return tensorFromFloat64(adt, out, outDims...)
}

// MatVec menghitung produk matriks-vektor rank-2 [m,n] x [n] -> [m].
func MatVec(a, x *tensor.Tensor) (*tensor.Tensor, error) {
	av, adt, aDims, err := readMatrix(a)
	if err != nil {
		return nil, err
	}
	xv, xdt, n, err := readVector(x)
	if err != nil {
		return nil, err
	}
	if adt != xdt {
		return nil, fmt.Errorf("%w: matvec requires same dtype", errs.ErrInvalidShape)
	}
	m, cols := aDims[0], aDims[1]
	if cols != n {
		return nil, fmt.Errorf("%w: matvec dimension mismatch: %d and %d", errs.ErrInvalidShape, cols, n)
	}
	out := make([]float64, m)
	for i := 0; i < m; i++ {
		var sum float64
		for j := 0; j < cols; j++ {
			sum += av[i*cols+j] * xv[j]
		}
		out[i] = sum
	}
	return vectorFromFloat64(adt, out)
}

// Transpose memutar sumbu tensor menurut permutasi axes. Tanpa axes, urutan
// sumbu dibalik (transpose penuh). Permutasi harus lengkap dan unik.
func Transpose(x *tensor.Tensor, axes ...int64) (*tensor.Tensor, error) {
	values, dt, dims, err := readDense(x, 1)
	if err != nil {
		return nil, err
	}
	if err := ensureFinite(values, "transpose input"); err != nil {
		return nil, err
	}
	rank := len(dims)
	perm := make([]int, rank)
	if len(axes) == 0 {
		for i := range perm {
			perm[i] = rank - 1 - i
		}
	} else {
		if len(axes) != rank {
			return nil, fmt.Errorf("%w: transpose expects %d axes, got %d", errs.ErrInvalidShape, rank, len(axes))
		}
		seen := make([]bool, rank)
		for i, axis := range axes {
			if axis < 0 || axis >= int64(rank) || seen[axis] {
				return nil, fmt.Errorf("%w: invalid transpose axis %d", errs.ErrInvalidShape, axis)
			}
			seen[axis] = true
			perm[i] = int(axis)
		}
	}
	outDims := make([]int64, rank)
	for i, p := range perm {
		outDims[i] = dims[p]
	}
	inStrides := rowMajorStrides(dims)
	outStrides := rowMajorStrides(outDims)
	out := make([]float64, len(values))
	for flat := 0; flat < len(out); flat++ {
		coords := coordsFromFlat(int64(flat), outDims, outStrides)
		src := int64(0)
		for i, p := range perm {
			src += coords[i] * inStrides[p]
		}
		out[flat] = values[src]
	}
	return tensorFromFloat64(dt, out, outDims...)
}

// Diag mengekstrak diagonal dari matriks rank-2 atau membuat matriks diagonal
// dari vektor rank-1.
func Diag(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x == nil {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := x.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.Shape().Rank() {
	case 1:
		v, dt, n, err := readVector(x)
		if err != nil {
			return nil, err
		}
		total, err := checkedAllocCount([]int64{int64(n), int64(n)}, 8)
		if err != nil {
			return nil, err
		}
		out := make([]float64, total)
		for i := 0; i < n; i++ {
			out[i*n+i] = v[i]
		}
		return matrixFromFloat64(dt, out, int64(n), int64(n))
	case 2:
		v, dt, dims, err := readMatrix(x)
		if err != nil {
			return nil, err
		}
		n := dims[0]
		if dims[1] < n {
			n = dims[1]
		}
		out := make([]float64, n)
		for i := 0; i < n; i++ {
			out[i] = v[i*dims[1]+i]
		}
		return vectorFromFloat64(dt, out)
	default:
		return nil, fmt.Errorf("%w: diag expects rank-1 or rank-2 tensor", errs.ErrInvalidShape)
	}
}

func readMatrix(t *tensor.Tensor) ([]float64, dtype.DType, [2]int, error) {
	v, dt, dims, err := readDense(t, 2)
	if err != nil {
		return nil, dtype.Invalid, [2]int{}, err
	}
	if len(dims) != 2 {
		return nil, dtype.Invalid, [2]int{}, fmt.Errorf("%w: expected rank-2 matrix", errs.ErrInvalidShape)
	}
	return v, dt, [2]int{int(dims[0]), int(dims[1])}, nil
}

func vectorFromFloat64(dt dtype.DType, values []float64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return tensor.From(out, int64(len(out)))
	case dtype.Float64:
		return tensor.From(values, int64(len(values)))
	default:
		return nil, fmt.Errorf("%w: %s", errs.ErrUnsupportedDType, dt)
	}
}
