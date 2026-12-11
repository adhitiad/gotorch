package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Scatter records scatter along axis (last write wins), output shape == data shape.
func (t *Tape) Scatter(data, index, src *Variable, axis int) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	dv, err := data.Value()
	if err != nil {
		return nil, err
	}
	defer dv.Close()
	iv, err := index.Value()
	if err != nil {
		return nil, err
	}
	defer iv.Close()
	sv, err := src.Value()
	if err != nil {
		return nil, err
	}
	defer sv.Close()
	out, err := scatterNumberTensor(dv, iv, sv, axis)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "scatter",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			idxVals, idxShape, err := readIntIndices(ins[1])
			if err != nil {
				return nil, err
			}
			gvals, dt, dShape, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			svals, _, _, err := readNumbers(ins[2])
			if err != nil {
				return nil, err
			}
			gradData := append([]float64(nil), gvals...)
			gradSrc := make([]float64, len(svals))
			ax := axis
			if ax < 0 {
				ax = len(dShape) + ax
			}
			dStrides := rowMajorStrides(dShape)
			iStrides := rowMajorStrides(idxShape)
			n := int64(1)
			for _, d := range idxShape {
				n *= d
			}
			// last-write-wins: only the last source writing a destination receives grad.
			lastWriter := make(map[int64]int64)
			for i := int64(0); i < n; i++ {
				coords := coordsFromFlat(i, idxShape, iStrides)
				idx := idxVals[i]
				if idx < 0 {
					idx += dShape[ax]
				}
				dCoords := append([]int64(nil), coords...)
				dCoords[ax] = idx
				di := flatFromCoords(dCoords, dStrides)
				lastWriter[di] = i
			}
			for di, i := range lastWriter {
				gradSrc[i] = gvals[di]
				gradData[di] = 0
			}
			gd, err := numberTensor(dt, gradData, dShape...)
			if err != nil {
				return nil, err
			}
			gs, err := numberTensor(dt, gradSrc, idxShape...)
			if err != nil {
				_ = gd.Close()
				return nil, err
			}
			gi, err := zeroLike(ins[1])
			if err != nil {
				_ = gd.Close()
				_ = gs.Close()
				return nil, err
			}
			return []*tensor.Tensor{gd, gi, gs}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 3 {
				return nil, errs.ErrNoGradient
			}
			td := tangents[0]
			ts := tangents[2]
			if td == nil && ts == nil {
				if output == nil {
					return nil, errs.ErrInvalidArgument
				}
				return fillLike(output, 0)
			}
			var err error
			if td == nil {
				td, err = fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				defer td.Close()
			}
			if ts == nil {
				ts, err = fillLike(ins[2], 0)
				if err != nil {
					return nil, err
				}
				defer ts.Close()
			}
			return scatterNumberTensor(td, ins[1], ts, axis)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return scatterNumberTensor(ins[0], ins[1], ins[2], axis)
		},
	}
	return t.applyOperation(op, []*Variable{data, index, src}, out)
}
