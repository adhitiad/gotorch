package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Split records splitting along axis into sizes.
// Split records splitting along axis into sizes.
func (t *Tape) Split(input *Variable, axis int, sizes []int64) ([]*Variable, error) {
	if t == nil || len(sizes) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	// Closure Backward/Forward/Recompute menangkap sizes; salin agar
	// mutasi slice pemanggil sesudah konstruksi tidak menggeser offset
	// gradien atau menyebabkan panic index di backward.
	sizes = append([]int64(nil), sizes...)
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	parts, err := splitNumberTensor(v, axis, sizes)
	_ = v.Close()
	if err != nil {
		return nil, err
	}
	outVars := make([]*Variable, 0, len(parts))
	for i, p := range parts {
		idx := i
		op := Operation{
			Name: "split",
			Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				full, err := fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				fvals, dt, fshape, err := readNumbers(full)
				_ = full.Close()
				if err != nil {
					return nil, err
				}
				gvals, _, gshape, err := readNumbers(gradOutput)
				if err != nil {
					return nil, err
				}
				ax := axis
				if ax < 0 {
					ax = len(fshape) + ax
				}
				off := int64(0)
				for k := 0; k < idx; k++ {
					off += sizes[k]
				}
				outStrides := rowMajorStrides(fshape)
				inStrides := rowMajorStrides(gshape)
				n := int64(1)
				for _, d := range gshape {
					n *= d
				}
				for k := int64(0); k < n; k++ {
					coords := coordsFromFlat(k, gshape, inStrides)
					coords[ax] += off
					oi := flatFromCoords(coords, outStrides)
					fvals[oi] = gvals[k]
				}
				res, err := numberTensor(dt, fvals, fshape...)
				if err != nil {
					return nil, err
				}
				return []*tensor.Tensor{res}, nil
			},
			Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
				if len(tangents) != 1 || tangents[0] == nil {
					return nil, errs.ErrNoGradient
				}
				parts, err := splitNumberTensor(tangents[0], axis, sizes)
				if err != nil {
					return nil, err
				}
				out := parts[idx]
				for j, pp := range parts {
					if j != idx {
						_ = pp.Close()
					}
				}
				return out, nil
			},
			Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
				parts, err := splitNumberTensor(ins[0], axis, sizes)
				if err != nil {
					return nil, err
				}
				out := parts[idx]
				for j, pp := range parts {
					if j != idx {
						_ = pp.Close()
					}
				}
				return out, nil
			},
		}
		ov, err := t.applyOperation(op, []*Variable{input}, p)
		_ = p.Close()
		if err != nil {
			return nil, err
		}
		outVars = append(outVars, ov)
	}
	return outVars, nil
}

// Where records elementwise selection: cond!=0 ? x : y.
func (t *Tape) Where(cond, x, y *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	cv, err := cond.Value()
	if err != nil {
		return nil, err
	}
	defer cv.Close()
	xv, err := x.Value()
	if err != nil {
		return nil, err
	}
	defer xv.Close()
	yv, err := y.Value()
	if err != nil {
		return nil, err
	}
	defer yv.Close()
	out, err := whereNumberTensors(cv, xv, yv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "where",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			cv, _, _, err := readNumbers(ins[0])
			if err != nil {
				return nil, err
			}
			gv, _, _, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			xz, err := zeroLike(ins[1])
			if err != nil {
				return nil, err
			}
			yz, err := fillLike(ins[2], 0)
			if err != nil {
				_ = xz.Close()
				return nil, err
			}
			xv, xdt, xshape, err := readNumbers(xz)
			if err != nil {
				_ = xz.Close()
				_ = yz.Close()
				return nil, err
			}
			yv, ydt, yshape, err := readNumbers(yz)
			if err != nil {
				_ = xz.Close()
				_ = yz.Close()
				return nil, err
			}
			_ = xz.Close()
			_ = yz.Close()
			for i := range gv {
				if cv[i] != 0 {
					xv[i] = gv[i]
				} else {
					yv[i] = gv[i]
				}
			}
			gx, err := numberTensor(xdt, xv, xshape...)
			if err != nil {
				return nil, err
			}
			gy, err := numberTensor(ydt, yv, yshape...)
			if err != nil {
				_ = gx.Close()
				return nil, err
			}
			gc, err := fillLike(ins[0], 0)
			if err != nil {
				_ = gx.Close()
				_ = gy.Close()
				return nil, err
			}
			return []*tensor.Tensor{gc, gx, gy}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 3 {
				return nil, errs.ErrNoGradient
			}
			if tangents[1] == nil && tangents[2] == nil {
				return fillLike(output, 0)
			}
			tx := tangents[1]
			ty := tangents[2]
			var err error
			if tx == nil {
				tx, err = fillLike(ins[1], 0)
				if err != nil {
					return nil, err
				}
				defer tx.Close()
			}
			if ty == nil {
				ty, err = fillLike(ins[2], 0)
				if err != nil {
					return nil, err
				}
				defer ty.Close()
			}
			return whereNumberTensors(ins[0], tx, ty)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return whereNumberTensors(ins[0], ins[1], ins[2])
		},
	}
	return t.applyOperation(op, []*Variable{cond, x, y}, out)
}

// Gather records gather along axis.
func (t *Tape) Gather(data, index *Variable, axis int) (*Variable, error) {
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
	out, err := gatherNumberTensor(dv, iv, axis)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "gather",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			idxVals, idxShape, err := readIntIndices(ins[1])
			if err != nil {
				return nil, err
			}
			gvals, dt, _, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			dvals, _, dShape, err := readNumbers(ins[0])
			if err != nil {
				return nil, err
			}
			out := make([]float64, len(dvals))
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
			for i := int64(0); i < n; i++ {
				coords := coordsFromFlat(i, idxShape, iStrides)
				idx := idxVals[i]
				if idx < 0 {
					idx += dShape[ax]
				}
				dCoords := append([]int64(nil), coords...)
				dCoords[ax] = idx
				out[flatFromCoords(dCoords, dStrides)] += gvals[i]
			}
			gd, err := numberTensor(dt, out, dShape...)
			if err != nil {
				return nil, err
			}
			gi, err := zeroLike(ins[1])
			if err != nil {
				_ = gd.Close()
				return nil, err
			}
			return []*tensor.Tensor{gd, gi}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) < 1 || tangents[0] == nil {
				if output == nil {
					return nil, errs.ErrInvalidArgument
				}
				return fillLike(output, 0)
			}
			return gatherNumberTensor(tangents[0], ins[1], axis)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return gatherNumberTensor(ins[0], ins[1], axis)
		},
	}
	return t.applyOperation(op, []*Variable{data, index}, out)
}
