package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// reluFloat64 menerapkan semantik ReLU reference yang sama dengan
// executeElementwise: NaN dan nilai positif dipertahankan, sisanya nol.
func reluFloat64(x float64) float64 {
	if math.IsNaN(x) || x > 0 {
		return x
	}
	return 0
}

// sigmoidFloat64 menerapkan semantik sigmoid reference yang sama dengan
// jalur elementwise terstage (1/(1+exp(-x))).
func sigmoidFloat64(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

// executeFusedElementwise menjalankan pola fused elementwise dalam satu
// lintasan atas elemen output: setiap input dibaca sekali melalui broadcast,
// operasi pertama dan kedua diterapkan pada register, dan hanya hasil akhir
// yang ditulis. Tidak ada tensor intermediate dan tidak ada dispatch kedua.
func (b *ReferenceCPUBackend) executeFusedElementwise(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased fused elementwise output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	width := dtBytes(spec.DType)
	outDims := out.Metadata.Shape().Dims()
	outStrides := out.Metadata.Strides()
	inputDims := make([][]int64, len(call.Inputs))
	inputStrides := make([][]int64, len(call.Inputs))
	for i, in := range call.Inputs {
		inputDims[i] = in.Metadata.Shape().Dims()
		inputStrides[i] = in.Metadata.Strides()
	}
	return b.parallelFor(ctx, count, func(start, end int64) error {
		var outCoordsStack [8]int64
		outCoords, outHeap := scratchCoords(outCoordsStack[:], len(outDims))
		if outHeap != nil {
			defer putScratchCoords(outHeap)
		}
		raws := make([][]byte, len(call.Inputs))
		for i := range raws {
			raws[i] = make([]byte, width)
		}
		outRaw := make([]byte, width)
		for i := start; i < end; i++ {
			if (i-start)&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := linearToCoords(outDims, i, outCoords); err != nil {
				return err
			}
			var vals [3]float64
			for k, in := range call.Inputs {
				elem, err := broadcastInputIndex(outCoords, inputDims[k], inputStrides[k])
				if err != nil {
					return err
				}
				value, err := readFloatElem(in, elem, spec.DType, raws[k])
				if err != nil {
					return err
				}
				vals[k] = value
			}
			var y float64
			switch spec.Operation {
			case OpFusedAddRelu:
				y = reluFloat64(vals[0] + vals[1])
			case OpFusedAddSigmoid:
				y = sigmoidFloat64(vals[0] + vals[1])
			case OpFusedAddAdd:
				y = (vals[0] + vals[1]) + vals[2]
			case OpFusedMulAdd:
				y = (vals[0] * vals[1]) + vals[2]
			case OpFusedMulMul:
				y = (vals[0] * vals[1]) * vals[2]
			case OpFusedElementwiseChain:
				y = (vals[0] + vals[1]) * vals[2]
			default:
				return errs.ErrUnsupportedOperation
			}
			encodeFloat(spec.DType, y, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}
