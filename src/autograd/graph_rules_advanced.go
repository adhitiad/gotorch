package autograd

import (
	"github.com/adhitiad/gotorch/src/errs"
)

func graphMatMulRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	rightT, err := g.Transpose(inputs[1], 1, 0)
	if err != nil {
		return nil, err
	}
	gx, err := g.MatMul(grad, rightT)
	if err != nil {
		return nil, err
	}
	leftT, err := g.Transpose(inputs[0], 1, 0)
	if err != nil {
		return nil, err
	}
	gy, err := g.MatMul(leftT, grad)
	if err != nil {
		return nil, err
	}
	return []*Variable{gx, gy}, nil
}

func graphReLURule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	mask, err := graphMask(g, inputs[0], func(v float64) float64 {
		if v > 0 {
			return 1
		}
		return 0
	})
	if err != nil {
		return nil, err
	}
	out, err := g.Mul(grad, mask)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphAbsRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	mask, err := graphMask(g, inputs[0], func(v float64) float64 {
		switch {
		case v > 0:
			return 1
		case v < 0:
			return -1
		default:
			return 0
		}
	})
	if err != nil {
		return nil, err
	}
	out, err := g.Mul(grad, mask)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphSqrtRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	_, dt, err := variableDims(inputs[0])
	if err != nil {
		return nil, err
	}
	two, err := graphConstant(g, dt, []float64{2})
	if err != nil {
		return nil, err
	}
	root, err := g.Sqrt(inputs[0])
	if err != nil {
		return nil, err
	}
	denominator, err := g.Mul(two, root)
	if err != nil {
		return nil, err
	}
	out, err := g.Div(grad, denominator)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphSigmoidRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	s, err := g.Sigmoid(inputs[0])
	if err != nil {
		return nil, err
	}
	_, dt, err := variableDims(inputs[0])
	if err != nil {
		return nil, err
	}
	one, err := graphConstant(g, dt, []float64{1})
	if err != nil {
		return nil, err
	}
	complement, err := g.Sub(one, s)
	if err != nil {
		return nil, err
	}
	scaled, err := g.Mul(grad, s)
	if err != nil {
		return nil, err
	}
	out, err := g.Mul(scaled, complement)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphTanhRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	th, err := g.Tanh(inputs[0])
	if err != nil {
		return nil, err
	}
	_, dt, err := variableDims(inputs[0])
	if err != nil {
		return nil, err
	}
	one, err := graphConstant(g, dt, []float64{1})
	if err != nil {
		return nil, err
	}
	squared, err := g.Mul(th, th)
	if err != nil {
		return nil, err
	}
	complement, err := g.Sub(one, squared)
	if err != nil {
		return nil, err
	}
	out, err := g.Mul(grad, complement)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

// graphReduceAxisRule membangun backward sum/mean sepanjang axes sebagai ops tape.
func graphReduceAxisRule(g *Tape, grad, input *Variable, axes []int, keepDims, mean bool) (*Variable, error) {
	dims, dt, err := variableDims(input)
	if err != nil {
		return nil, err
	}
	rank := len(dims)
	seen := make([]bool, rank)
	// Axes kosong berarti semua sumbu (semantik normalizeAxes orde-1);
	// tanpa normalisasi ini count tetap 1 dan keepShape tidak
	// menyusutkan dimensi mana pun (skala mean orde-2 salah).
	if len(axes) == 0 {
		for i := range seen {
			seen[i] = true
		}
	}
	for _, axis := range axes {
		ax := axis
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank || seen[ax] {
			return nil, errs.ErrInvalidArgument
		}
		seen[ax] = true
	}
	keepShape := make([]int64, rank)
	count := int64(1)
	for i, d := range dims {
		keepShape[i] = d
		if seen[i] {
			keepShape[i] = 1
			count *= d
		}
	}
	value := grad
	if !keepDims {
		value, err = g.Reshape(value, keepShape...)
		if err != nil {
			return nil, err
		}
	}
	if mean {
		if count == 0 {
			return nil, errs.ErrInvalidArgument
		}
		scale, err := graphConstant(g, dt, []float64{1 / float64(count)})
		if err != nil {
			return nil, err
		}
		value, err = g.Mul(value, scale)
		if err != nil {
			return nil, err
		}
	}
	return graphBroadcastLike(g, value, input)
}
