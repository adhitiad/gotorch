package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func sigmoidRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return sigmoidNumberTensor(inputs[0])
}
func tanhRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return tanhNumberTensor(inputs[0])
}
func maxRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return maxNumberTensors(inputs[0], inputs[1])
}
func minRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return minNumberTensors(inputs[0], inputs[1])
}
func gtRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return gtNumberTensors(inputs[0], inputs[1])
}
func ltRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return ltNumberTensors(inputs[0], inputs[1])
}
func eqRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return eqNumberTensors(inputs[0], inputs[1])
}

// Reshape records a reshape to newShape. Numel must match. Backward reshapes gradient to input shape.
func (t *Tape) Reshape(input *Variable, newShape ...int64) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	// Snapshot bentuk: closure Forward/Recompute/GraphForward menangkap
	// slice ini, sehingga mutasi slice pemanggil sesudah pencatatan
	// tidak boleh mengubah op yang tercatat (konsisten dengan Transpose
	// dan Split yang menyalin defensif).
	targetShape := append([]int64(nil), newShape...)
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	out, err := reshapeNumberTensor(value, targetShape)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	inMeta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	oldShape := inMeta.Shape().Dims()
	op := Operation{
		Name: "reshape",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			g, err := reshapeNumberTensor(gradOutput, oldShape)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return reshapeNumberTensor(tangents[0], targetShape)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return reshapeNumberTensor(inputs[0], targetShape)
		},
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.Reshape(inputs[0], targetShape...)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			inDims, _, err := variableDims(inputs[0])
			if err != nil {
				return nil, err
			}
			out, err := g.Reshape(grad, inDims...)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, out)
}

// View is an alias of Reshape in the tape snapshot model. It returns a reshaped
// Variable; values are copied snapshots, not storage aliases.
func (t *Tape) View(input *Variable, newShape ...int64) (*Variable, error) {
	return t.Reshape(input, newShape...)
}

// Transpose records an axis permutation. Backward applies inverse permutation.
func (t *Tape) Transpose(input *Variable, axes ...int) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	axesCopy := append([]int(nil), axes...)
	out, err := transposeNumberTensor(value, axesCopy)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	inv := inverseAxes(axesCopy)
	op := Operation{
		Name: "transpose",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			g, err := transposeNumberTensor(gradOutput, inv)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return transposeNumberTensor(tangents[0], axesCopy)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return transposeNumberTensor(inputs[0], axesCopy)
		},
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.Transpose(inputs[0], axesCopy...)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			out, err := g.Transpose(grad, inv...)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, out)
}

// Concat records concatenation along axis. Gradients are split back to input shapes.
func (t *Tape) Concat(inputs []*Variable, axis int) (*Variable, error) {
	if t == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	vals := make([]*tensor.Tensor, 0, len(inputs))
	for _, in := range inputs {
		v, err := in.Value()
		if err != nil {
			for _, vv := range vals {
				_ = vv.Close()
			}
			return nil, err
		}
		vals = append(vals, v)
	}
	out, err := concatNumberTensors(vals, axis)
	for _, v := range vals {
		_ = v.Close()
	}
	if err != nil {
		return nil, err
	}
	defer out.Close()
	sizes := make([]int64, len(inputs))
	for i, in := range inputs {
		v, err := in.Value()
		if err != nil {
			return nil, err
		}
		m, _ := v.Metadata()
		_ = v.Close()
		ax := axis
		if ax < 0 {
			ax = m.Shape().Rank() + ax
		}
		sizes[i] = m.Shape().Dims()[ax]
	}
	op := Operation{
		Name: "concat",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			parts, err := splitNumberTensor(gradOutput, axis, sizes)
			if err != nil {
				return nil, err
			}
			return parts, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			nonNil := make([]*tensor.Tensor, 0, len(tangents))
			owned := make([]bool, len(tangents))
			closeOwned := func() {
				for j, n := range nonNil {
					if owned[j] {
						_ = n.Close()
					}
				}
			}
			for i, tan := range tangents {
				if tan != nil {
					nonNil = append(nonNil, tan)
					continue
				}
				z, err := fillLikeFromVar(inputs[i])
				if err != nil {
					closeOwned()
					return nil, err
				}
				owned[i] = true
				nonNil = append(nonNil, z)
			}
			out, err := concatNumberTensors(nonNil, axis)
			closeOwned()
			return out, err
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return concatNumberTensors(ins, axis)
		},
	}
	return t.applyOperation(op, inputs, out)
}

func fillLikeFromVar(v *Variable) (*tensor.Tensor, error) {
	val, err := v.Value()
	if err != nil {
		return nil, err
	}
	defer val.Close()
	return fillLike(val, 0)
}

// Stack records stacking along axis.
func (t *Tape) Stack(inputs []*Variable, axis int) (*Variable, error) {
	if t == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	vals := make([]*tensor.Tensor, 0, len(inputs))
	for _, in := range inputs {
		v, err := in.Value()
		if err != nil {
			for _, vv := range vals {
				_ = vv.Close()
			}
			return nil, err
		}
		vals = append(vals, v)
	}
	out, err := stackNumberTensors(vals, axis)
	for _, v := range vals {
		_ = v.Close()
	}
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "stack",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			return unstackNumberTensor(gradOutput, axis)
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			nonNil := make([]*tensor.Tensor, 0, len(tangents))
			owned := make([]bool, len(tangents))
			closeOwned := func() {
				for j, n := range nonNil {
					if owned[j] {
						_ = n.Close()
					}
				}
			}
			for i, tan := range tangents {
				if tan != nil {
					nonNil = append(nonNil, tan)
					continue
				}
				z, err := fillLikeFromVar(inputs[i])
				if err != nil {
					closeOwned()
					return nil, err
				}
				owned[i] = true
				nonNil = append(nonNil, z)
			}
			out, err := stackNumberTensors(nonNil, axis)
			closeOwned()
			return out, err
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return stackNumberTensors(ins, axis)
		},
	}
	return t.applyOperation(op, inputs, out)
}
