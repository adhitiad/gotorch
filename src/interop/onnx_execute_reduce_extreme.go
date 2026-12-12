package interop

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// executeReduceExtremeNode mengeksekusi ReduceMax/ReduceMin sebagai
// kernel executor (pola tranche-2): semantik mengikuti ReduceSum untuk
// axes (input konstan int64 atau atribut) dan keepdims, dengan elemen
// identitas -Inf/+Inf. Reduksi atas himpunan kosong menghasilkan
// identitas pada setiap elemen output.
func (e *ONNXExecutor) executeReduceExtremeNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor, minimize bool) error {
	if len(inputs) == 0 || inputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataTensor := inputs[0]
	values, dt, err := readFloat64Values(dataTensor, node.OpType+" input")
	if err != nil {
		return err
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	dims := meta.Shape().Dims()

	axesRaw, keepDims, err := e.resolveReduceAxes(node, inputs)
	if err != nil {
		return err
	}
	if len(axesRaw) == 0 {
		if attributeInt(node, "noop_with_empty_axes") != 0 {
			out, err := e.allocateNamedOutput(node.Outputs[0], dt, dims)
			if err != nil {
				return err
			}
			if err := writeFloat64Values(out, values); err != nil {
				return err
			}
			e.values[node.Outputs[0]] = out
			return nil
		}
		axesRaw = allAxes(len(dims))
	}
	normalized, err := normalizeReduceAxes(axesRaw, len(dims), node.OpType)
	if err != nil {
		return err
	}
	reduced := make([]bool, len(dims))
	for _, ax := range normalized {
		reduced[ax] = true
	}
	// Peta dimensi input -> posisi pada output dan stride output,
	// sekaligus produk akhir.
	outPos := make([]int, len(dims))
	var outDims []int64
	for i, d := range dims {
		if reduced[i] {
			if keepDims {
				outPos[i] = len(outDims)
				outDims = append(outDims, 1)
			} else {
				outPos[i] = -1
			}
			continue
		}
		outPos[i] = len(outDims)
		outDims = append(outDims, d)
	}
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	outStrides := make([]int64, len(outDims))
	outNumel := int64(1)
	for i := len(outDims) - 1; i >= 0; i-- {
		outStrides[i] = outNumel
		outNumel *= outDims[i]
	}
	identity := math.Inf(-1)
	if minimize {
		identity = math.Inf(1)
	}
	outValues := make([]float64, outNumel)
	for i := range outValues {
		outValues[i] = identity
	}
	// Stride input baris-major untuk decoding koordinat.
	inStrides := make([]int64, len(dims))
	stride := int64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		inStrides[i] = stride
		if dims[i] > 0 {
			stride *= dims[i]
		}
	}
	coords := make([]int64, len(dims))
	for flat, v := range values {
		if flat&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		rem := int64(flat)
		for i := len(dims) - 1; i >= 0; i-- {
			if dims[i] == 0 {
				coords[i] = 0
				continue
			}
			coords[i] = rem % dims[i]
			rem /= dims[i]
		}
		outFlat := int64(0)
		for i := range dims {
			if outPos[i] >= 0 && !reduced[i] {
				outFlat += coords[i] * outStrides[outPos[i]]
			}
		}
		if minimize {
			if v < outValues[outFlat] {
				outValues[outFlat] = v
			}
		} else if v > outValues[outFlat] {
			outValues[outFlat] = v
		}
	}
	out, err := e.allocateNamedOutput(node.Outputs[0], dt, outDims)
	if err != nil {
		return err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}
