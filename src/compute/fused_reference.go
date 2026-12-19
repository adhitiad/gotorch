package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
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

// fusedElementwiseValue menerapkan pola fused pada nilai input (maks tiga).
// Dipakai jalur generik dan fast path contiguous sehingga aritmetikanya tidak
// pernah menyimpang satu sama lain.
func fusedElementwiseValue(op string, vals [3]float64) (float64, error) {
	switch op {
	case OpFusedAddRelu:
		return reluFloat64(vals[0] + vals[1]), nil
	case OpFusedAddSigmoid:
		return sigmoidFloat64(vals[0] + vals[1]), nil
	case OpFusedAddAdd:
		return (vals[0] + vals[1]) + vals[2], nil
	case OpFusedMulAdd:
		return (vals[0] * vals[1]) + vals[2], nil
	case OpFusedMulMul:
		return (vals[0] * vals[1]) * vals[2], nil
	case OpFusedElementwiseChain:
		return (vals[0] + vals[1]) * vals[2], nil
	case OpFusedSigmoidMul:
		// sigmoid gating / SiLU-SwiGLU: sigmoid(v0) * v1 (SiLU when v0==v1).
		return sigmoidFloat64(vals[0]) * vals[1], nil
	default:
		return 0, errs.ErrUnsupportedOperation
	}
}

// executeFusedElementwise menjalankan pola fused elementwise dalam satu
// lintasan atas elemen output: setiap input dibaca sekali melalui broadcast,
// operasi pertama dan kedua diterapkan pada register, dan hanya hasil akhir
// yang ditulis. Tidak ada tensor intermediate dan tidak ada dispatch kedua.
func (b *ReferenceCPUBackend) executeFusedElementwise(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) error {
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased fused elementwise output is not supported; use a separate output storage", errs.ErrInvalidArgument)
	}
	// Fast path kontigu same-shape (T49.4): tanpa broadcast, akses via typed
	// view langsung; aritmetika float64 identik dengan jalur generik sehingga
	// hasilnya bit-identik.
	if handled, err := b.executeFusedElementwiseContiguous(ctx, spec, call, out, count); handled {
		return err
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
			y, err := fusedElementwiseValue(spec.Operation, vals)
			if err != nil {
				return err
			}
			encodeFloat(spec.DType, y, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords, outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}

// executeFusedElementwiseContiguous menjalankan fast path fused elementwise
// bila semua input dan output kontigu dengan bentuk yang sama (tanpa
// broadcast). Nilai dibaca dari typed view langsung (float32/float64), pola
// dihitung dalam float64, lalu dibulatkan sekali ke dtype storage persis
// seperti jalur generik. handled=false berarti jalur generik harus dipakai.
func (b *ReferenceCPUBackend) executeFusedElementwiseContiguous(ctx context.Context, spec KernelSpec, call Invocation, out Argument, count int64) (bool, error) {
	if out.Metadata.Layout() != tensor.LayoutContiguous {
		return false, nil
	}
	for _, in := range call.Inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous || !sameShape(in.Metadata, out.Metadata) {
			return false, nil
		}
	}
	switch spec.DType {
	case dtype.Float32:
		outView, ok := float32DirectView(out, count)
		if !ok {
			return false, nil
		}
		inViews := make([][]float32, len(call.Inputs))
		for i, in := range call.Inputs {
			view, ok := float32DirectView(in, count)
			if !ok {
				return false, nil
			}
			inViews[i] = view
		}
		return true, b.parallelFor(ctx, count, func(start, end int64) error {
			for i := start; i < end; i++ {
				var vals [3]float64
				for k := range inViews {
					vals[k] = float64(inViews[k][i])
				}
				y, err := fusedElementwiseValue(spec.Operation, vals)
				if err != nil {
					return err
				}
				outView[i] = float32(y)
			}
			return nil
		})
	case dtype.Float64:
		outView, ok := float64DirectView(out, count)
		if !ok {
			return false, nil
		}
		inViews := make([][]float64, len(call.Inputs))
		for i, in := range call.Inputs {
			view, ok := float64DirectView(in, count)
			if !ok {
				return false, nil
			}
			inViews[i] = view
		}
		return true, b.parallelFor(ctx, count, func(start, end int64) error {
			for i := start; i < end; i++ {
				var vals [3]float64
				for k := range inViews {
					vals[k] = inViews[k][i]
				}
				y, err := fusedElementwiseValue(spec.Operation, vals)
				if err != nil {
					return err
				}
				outView[i] = y
			}
			return nil
		})
	default:
		return false, nil
	}
}
