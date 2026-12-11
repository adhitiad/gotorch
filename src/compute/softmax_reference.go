package compute

import (
	"context"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func normalizeSoftmaxAxis(spec KernelSpec, rank int) (int, bool) {
	if len(spec.Axes) > 1 {
		return 0, false
	}
	if rank == 0 {
		return 0, len(spec.Axes) == 0
	}
	axis := rank - 1
	if len(spec.Axes) == 1 {
		axis = spec.Axes[0]
		if axis < 0 {
			axis += rank
		}
	}
	if axis < 0 || axis >= rank {
		return 0, false
	}
	return axis, true
}

func softmaxShapeOK(spec KernelSpec, inMeta, outMeta tensor.Metadata) bool {
	if _, ok := normalizeSoftmaxAxis(spec, inMeta.Shape().Rank()); !ok {
		return false
	}
	return sameShape(inMeta, outMeta)
}

// executeSoftmax menjalankan softmax yang stabil-numerik di sepanjang axis
// terpilih (default sumbu terakhir): maksimum per irisan dikurangkan sebelum
// eksponensiasi, akumulasi dalam float64.
func (b *ReferenceCPUBackend) executeSoftmax(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	inDims := call.Inputs[0].Metadata.Shape().Dims()
	inStrides := call.Inputs[0].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	axis, ok := normalizeSoftmaxAxis(spec, len(inDims))
	if !ok {
		return errs.ErrInvalidArgument
	}
	if len(inDims) == 0 {
		// Softmax atas skalar tunggal adalah 1.
		raw := make([]byte, dtBytes(spec.DType))
		encodeFloat(spec.DType, 1, raw)
		return writeFloatAt(out, outStrides, []int64{}, raw)
	}
	dimSize := inDims[axis]
	if dimSize == 0 {
		return nil
	}
	if dimSize > stagedMaxElements {
		return errs.ErrResourceExhausted
	}
	// Penjaga aliasing keluaran sama seperti kernel generik lain: slice
	// dibaca penuh lalu ditulis per slice, sehingga keluaran yang
	// beralias geser di atas input yang sama akan mengotori slice input
	// yang belum dibaca.
	if outputAliasesAnyInput(out, call.Inputs) {
		return errs.ErrInvalidArgument
	}
	slices := int64(1)
	for d, size := range inDims {
		if d != axis {
			slices *= size
		}
	}
	width := dtBytes(spec.DType)
	return b.parallelFor(ctx, slices, func(start, end int64) error {
		coords := make([]int64, len(inDims))
		raw := make([]byte, width)
		vals := make([]float64, dimSize)
		for slice := start; slice < end; slice++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			rem := slice
			for d := len(inDims) - 1; d >= 0; d-- {
				if d == axis {
					coords[d] = 0
					continue
				}
				coords[d] = rem % inDims[d]
				rem /= inDims[d]
			}
			max := math.Inf(-1)
			for j := int64(0); j < dimSize; j++ {
				coords[axis] = j
				v, err := readFloatAt(call.Inputs[0], inStrides, coords, spec.DType, raw)
				if err != nil {
					return err
				}
				vals[j] = v
				if j == 0 || v > max {
					max = v
				}
			}
			sum := float64(0)
			for j := range vals {
				vals[j] = math.Exp(vals[j] - max)
				sum += vals[j]
			}
			for j := int64(0); j < dimSize; j++ {
				coords[axis] = j
				encodeFloat(spec.DType, vals[j]/sum, raw)
				if err := writeFloatAt(out, outStrides, coords, raw); err != nil {
					return err
				}
			}
		}
		return nil
	})
}
