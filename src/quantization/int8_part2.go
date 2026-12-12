package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// dequantizePerBlockInt8 mengonversi int8 ke float32 per blok.
func dequantizePerBlockInt8(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := blockedCeilBlocks(int64(len(qvalues)), params.BlockSize)
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(qvalues)) {
			end = int64(len(qvalues))
		}
		for i := start; i < end; i++ {
			fvalues[i] = float32((float64(qvalues[i]) - float64(zp)) * scale)
		}
	}
	return nil
}

// BlockWeightQuantParams menyimpan metadata kuantisasi blockwise untuk matriks
// bobot 2D (M x N). Matriks dibagi menjadi blok-blok seukuran blockM x blockN,
// dan setiap blok memiliki skala serta titik-nol sendiri. Ini adalah pola
// umum untuk weight quantization di model bahasa besar (misalnya GGUF-style
// blockwise quantization).
type BlockWeightQuantParams struct {
	// BlockM adalah ukuran blok pada dimensi baris (M).
	BlockM int64
	// BlockN adalah ukuran blok pada dimensi kolom (N).
	BlockN int64
	// Scales berisi skala per block, jumlahnya = numBlocksM * numBlocksN.
	Scales []float64
	// ZeroPoints berisi titik-nol per block, selaras dengan Scales.
	ZeroPoints []int64
}

// NumBlocksM mengembalikan jumlah block pada dimensi baris untuk matriks M x N.
func (p BlockWeightQuantParams) NumBlocksM(m int64) int64 {
	if p.BlockM <= 0 || m <= 0 {
		return 0
	}
	return (m-1)/p.BlockM + 1
}

// NumBlocksN mengembalikan jumlah block pada dimensi kolom untuk matriks M x N.
func (p BlockWeightQuantParams) NumBlocksN(n int64) int64 {
	if p.BlockN <= 0 || n <= 0 {
		return 0
	}
	return (n-1)/p.BlockN + 1
}

// TotalBlocks mengembalikan total jumlah block untuk matriks M x N.
// Produk yang overflow dijenuhkan ke math.MaxInt64 agar tidak pernah
// sama dengan len(Scales) yang valid dan Validate menolaknya.
func (p BlockWeightQuantParams) TotalBlocks(m, n int64) int64 {
	a := p.NumBlocksM(m)
	b := p.NumBlocksN(n)
	if a > 0 && b > math.MaxInt64/a {
		return math.MaxInt64
	}
	return a * b
}

// Validate memastikan parameter blockwise weight valid.
func (p BlockWeightQuantParams) Validate(m, n int64) error {
	if p.BlockM <= 0 {
		return fmt.Errorf("%w: blockM must be positive, got %d", errs.ErrInvalidArgument, p.BlockM)
	}
	if p.BlockN <= 0 {
		return fmt.Errorf("%w: blockN must be positive, got %d", errs.ErrInvalidArgument, p.BlockN)
	}
	total := p.TotalBlocks(m, n)
	if int64(len(p.Scales)) != total || int64(len(p.ZeroPoints)) != total {
		return fmt.Errorf("%w: blockwise weight requires %d scales and zero points, got %d and %d",
			errs.ErrInvalidArgument, total, len(p.Scales), len(p.ZeroPoints))
	}
	for _, scale := range p.Scales {
		if !(scale > 0) || math.IsInf(scale, 1) {
			return fmt.Errorf("%w: blockwise scale must be positive and finite, got %g", errs.ErrInvalidArgument, scale)
		}
	}
	return nil
}

// QuantizeWeightBlockwise mengonversi matriks float32 M x N ke tensor int8
// dengan kuantisasi blockwise. Setiap block seukuran blockM x blockN
// dikuantisasi dengan skala dan titik-nolnya sendiri. Output adalah tensor
// int8 dengan bentuk [M, N]. Metadata blockwise disimpan secara terpisah
// (bukan dalam tensor) karena tensor hanya menyimpan nilai int8.
func QuantizeWeightBlockwise(matrix []float32, m, n int64, params BlockWeightQuantParams) (*tensor.Tensor, error) {
	if matrix == nil {
		return nil, errs.ErrInvalidArgument
	}
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("%w: matrix dimensions must be positive, got %d x %d", errs.ErrInvalidArgument, m, n)
	}
	if m > 0 && n > math.MaxInt64/m {
		return nil, errs.ErrShapeOverflow
	}
	if int64(len(matrix)) != m*n {
		return nil, fmt.Errorf("%w: matrix length %d != m*n (%d)", errs.ErrInvalidArgument, len(matrix), m*n)
	}
	if err := params.Validate(m, n); err != nil {
		return nil, err
	}

	numBlocksM := params.NumBlocksM(m)
	numBlocksN := params.NumBlocksN(n)

	qvalues := make([]int8, m*n)
	for br := int64(0); br < numBlocksM; br++ {
		rowStart := br * params.BlockM
		rowEnd := rowStart + params.BlockM
		if rowEnd > m {
			rowEnd = m
		}
		for bc := int64(0); bc < numBlocksN; bc++ {
			colStart := bc * params.BlockN
			colEnd := colStart + params.BlockN
			if colEnd > n {
				colEnd = n
			}
			blockIdx := br*numBlocksN + bc
			scale := params.Scales[blockIdx]
			zp := params.ZeroPoints[blockIdx]
			for r := rowStart; r < rowEnd; r++ {
				for c := colStart; c < colEnd; c++ {
					q := saturateQuantize(float64(matrix[r*n+c]), scale, zp)
					if q < Int8Min {
						q = Int8Min
					}
					if q > Int8Max {
						q = Int8Max
					}
					qvalues[r*n+c] = int8(q)
				}
			}
		}
	}

	out, err := tensor.NewTensor(dtype.Int8, m, n)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, qvalues); err != nil {
		out.Close()
		return nil, err
	}
	return out, nil
}

// DequantizeWeightBlockwise mengonversi tensor int8 M x N kembali ke float32
// menggunakan parameter blockwise weight.
func DequantizeWeightBlockwise(q *tensor.Tensor, m, n int64, params BlockWeightQuantParams) ([]float32, error) {
	if q == nil {
		return nil, errs.ErrInvalidArgument
	}
	// Validasi dimensi yang sama dengan QuantizeWeightBlockwise:
	// tanpa ini, m*n yang overflow wrap dapat lolos pemeriksaan
	// panjang di bawah lalu panic index pada loop pertama.
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("%w: matrix dimensions must be positive, got %d x %d", errs.ErrInvalidArgument, m, n)
	}
	if n > math.MaxInt64/m {
		return nil, errs.ErrShapeOverflow
	}
	if err := params.Validate(m, n); err != nil {
		return nil, err
	}
	meta, err := q.Metadata()
	if err != nil {
		return nil, err
	}
	if meta.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: expected int8 tensor, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
	qvalues, err := tensor.Read[int8](q)
	if err != nil {
		return nil, err
	}
	if int64(len(qvalues)) != m*n {
		return nil, fmt.Errorf("%w: tensor length %d != m*n (%d)", errs.ErrInvalidArgument, len(qvalues), m*n)
	}

	numBlocksM := params.NumBlocksM(m)
	numBlocksN := params.NumBlocksN(n)

	fvalues := make([]float32, m*n)
	for br := int64(0); br < numBlocksM; br++ {
		rowStart := br * params.BlockM
		rowEnd := rowStart + params.BlockM
		if rowEnd > m {
			rowEnd = m
		}
		for bc := int64(0); bc < numBlocksN; bc++ {
			colStart := bc * params.BlockN
			colEnd := colStart + params.BlockN
			if colEnd > n {
				colEnd = n
			}
			blockIdx := br*numBlocksN + bc
			scale := params.Scales[blockIdx]
			zp := params.ZeroPoints[blockIdx]
			for r := rowStart; r < rowEnd; r++ {
				for c := colStart; c < colEnd; c++ {
					fvalues[r*n+c] = float32((float64(qvalues[r*n+c]) - float64(zp)) * scale)
				}
			}
		}
	}
	return fvalues, nil
}
