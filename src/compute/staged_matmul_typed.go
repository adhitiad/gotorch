package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// executeMatMulContiguousTyped menjalankan matmul rank-2 contiguous float32/float64
// dengan view bertipe langsung (TASK_48 T48.2): menghindari staging []float64
// penuh untuk input dan, bila mungkin, menulis langsung ke output. Akumulasi
// float32 memakai float64 agar identik dengan jalur referensi terstage
// (konversi float32->float64 per elemen, jumlah sekuensial float64).
// handled=false berarti pemanggil harus memakai jalur lama.
func (b *ReferenceCPUBackend) executeMatMulContiguousTyped(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) (bool, error) {
	aDims := call.Inputs[0].Metadata.Shape().Dims()
	bDims := call.Inputs[1].Metadata.Shape().Dims()
	m, k, n := aDims[0], aDims[1], bDims[1]
	outCount := m * n
	if outCount < 0 {
		return false, errs.ErrOutOfBounds
	}
	// Matmul membaca input berulang; direct-output hanya aman bila storage
	// output tidak overlap dengan input. Jika overlap, fallback ke jalur
	// staging lama yang menyalin input penuh sebelum menulis output.
	if storagesOverlap(out.Storage, call.Inputs[0].Storage) || storagesOverlap(out.Storage, call.Inputs[1].Storage) {
		return false, nil
	}
	switch spec.DType {
	case dtype.Float32:
		a, ok := float32DirectView(call.Inputs[0], m*k)
		if !ok {
			return false, nil
		}
		bb, ok := float32DirectView(call.Inputs[1], k*n)
		if !ok {
			return false, nil
		}
		outView, outDirect := float32DirectView(out, outCount)
		if !outDirect {
			// Hanya jalur direct-output yang dioptimasi di sini; non-direct
			// memakai jalur staging lama agar tidak duplikasi encode lintas build-tag.
			return false, nil
		}
		outVals := outView
		err := b.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			acc := make([]float64, matMulRowBlock*int(n))
			for blockStart := rowStart; blockStart < rowEnd; blockStart += matMulRowBlock {
				blockRows := rowEnd - blockStart
				if blockRows > matMulRowBlock {
					blockRows = matMulRowBlock
				}
				blockAcc := acc[:blockRows*n]
				for i := range blockAcc {
					blockAcc[i] = 0
				}
				for kk := int64(0); kk < k; kk++ {
					if kk&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					bRow := bb[kk*n : kk*n+n]
					for r := int64(0); r < blockRows; r++ {
						x := float64(a[(blockStart+r)*k+kk])
						rowAcc := blockAcc[r*n : r*n+n]
						for col := int64(0); col < n; col++ {
							rowAcc[col] += x * float64(bRow[col])
						}
					}
				}
				for r := int64(0); r < blockRows; r++ {
					dstRow := outVals[(blockStart+r)*n : (blockStart+r)*n+n]
					srcRow := blockAcc[r*n : r*n+n]
					if applyRelu {
						for col := int64(0); col < n; col++ {
							dstRow[col] = float32(reluFloat64(srcRow[col]))
						}
					} else {
						for col := int64(0); col < n; col++ {
							dstRow[col] = float32(srcRow[col])
						}
					}
				}
			}
			return nil
		})
		if err != nil {
			return true, err
		}
		return true, nil
	case dtype.Float64:
		a, ok := float64DirectView(call.Inputs[0], m*k)
		if !ok {
			return false, nil
		}
		bb, ok := float64DirectView(call.Inputs[1], k*n)
		if !ok {
			return false, nil
		}
		outView, outDirect := float64DirectView(out, outCount)
		if !outDirect {
			return false, nil
		}
		outVals := outView
		err := b.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			acc := make([]float64, matMulRowBlock*int(n))
			for blockStart := rowStart; blockStart < rowEnd; blockStart += matMulRowBlock {
				blockRows := rowEnd - blockStart
				if blockRows > matMulRowBlock {
					blockRows = matMulRowBlock
				}
				blockAcc := acc[:blockRows*n]
				for i := range blockAcc {
					blockAcc[i] = 0
				}
				for kk := int64(0); kk < k; kk++ {
					if kk&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					bRow := bb[kk*n : kk*n+n]
					for r := int64(0); r < blockRows; r++ {
						x := a[(blockStart+r)*k+kk]
						rowAcc := blockAcc[r*n : r*n+n]
						for col := int64(0); col < n; col++ {
							rowAcc[col] += x * bRow[col]
						}
					}
				}
				for r := int64(0); r < blockRows; r++ {
					dstRow := outVals[(blockStart+r)*n : (blockStart+r)*n+n]
					srcRow := blockAcc[r*n : r*n+n]
					if applyRelu {
						for col := int64(0); col < n; col++ {
							dstRow[col] = reluFloat64(srcRow[col])
						}
					} else {
						copy(dstRow, srcRow)
					}
				}
			}
			return nil
		})
		if err != nil {
			return true, err
		}
		return true, nil
	default:
		return false, nil
	}
}
