package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func addBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	left, err := reduceGradientTo(gradOutput, inputs[0])
	if err != nil {
		return nil, err
	}
	right, err := reduceGradientTo(gradOutput, inputs[1])
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func addForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	switch {
	case tangents[0] == nil && tangents[1] == nil:
		return nil, errs.ErrNoGradient
	case tangents[0] == nil:
		return tangents[1].Copy()
	case tangents[1] == nil:
		return tangents[0].Copy()
	default:
		return addNumberTensors(tangents[0], tangents[1])
	}
}

func mulBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	leftFull, err := multiplyNumberTensors(gradOutput, inputs[1])
	if err != nil {
		return nil, err
	}
	rightFull, err := multiplyNumberTensors(gradOutput, inputs[0])
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func mulForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	var result *tensor.Tensor
	if tangents[0] != nil {
		var err error
		result, err = multiplyNumberTensors(tangents[0], inputs[1])
		if err != nil {
			return nil, err
		}
	}
	if tangents[1] != nil {
		term, err := multiplyNumberTensors(inputs[0], tangents[1])
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		if result == nil {
			return term, nil
		}
		combined, addErr := addNumberTensors(result, term)
		_ = result.Close()
		_ = term.Close()
		if addErr != nil {
			return nil, addErr
		}
		result = combined
	}
	if result == nil {
		return nil, errs.ErrNoGradient
	}
	return result, nil
}

func sumBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	seed, _, _, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if len(seed) != 1 {
		return nil, errs.ErrGradientShapeMismatch
	}
	gradient, err := fillLike(inputs[0], seed[0])
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradient}, nil
}

func sumForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return sumNumberTensor(tangents[0])
}

func subBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	leftFull, err := gradOutput.Copy()
	if err != nil {
		return nil, err
	}
	rightFull, err := negateNumberTensor(gradOutput)
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func subForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	switch {
	case tangents[0] == nil && tangents[1] == nil:
		return nil, errs.ErrNoGradient
	case tangents[0] == nil:
		return negateNumberTensor(tangents[1])
	case tangents[1] == nil:
		return tangents[0].Copy()
	default:
		return subtractNumberTensors(tangents[0], tangents[1])
	}
}

func divBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	// d/dx x/y = 1/y
	leftFull, err := divideNumberTensors(gradOutput, inputs[1])
	if err != nil {
		return nil, err
	}
	// d/dy x/y = -x/y^2, dihitung sebagai -((x/y)*grad)/y: membentuk
	// y*y sebagai tensor dtype input overflow/underflow semu untuk
	// |y| besar/kecil (mis. y=1e20 float32 -> y*y=+Inf -> grad 0),
	// padahal intermediate x/y adalah nilai output forward itu sendiri.
	ratio, err := divideNumberTensors(inputs[0], inputs[1])
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	prod, err := multiplyNumberTensors(ratio, gradOutput)
	_ = ratio.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	xOverY2, err := divideNumberTensors(prod, inputs[1])
	_ = prod.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	rightFull, err := negateNumberTensor(xOverY2)
	_ = xOverY2.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func divForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	var result *tensor.Tensor
	if tangents[0] != nil {
		var err error
		result, err = divideNumberTensors(tangents[0], inputs[1])
		if err != nil {
			return nil, err
		}
	}
	if tangents[1] != nil {
		// Suku y: -((x/y)*tangent)/y — hindari intermediate y*y dalam
		// dtype input yang overflow/underflow semu (lihat divBackward).
		ratio, err := divideNumberTensors(inputs[0], inputs[1])
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		prod, err := multiplyNumberTensors(ratio, tangents[1])
		_ = ratio.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		scaled, err := divideNumberTensors(prod, inputs[1])
		_ = prod.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		term, err := negateNumberTensor(scaled)
		_ = scaled.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		if result == nil {
			return term, nil
		}
		combined, addErr := addNumberTensors(result, term)
		_ = result.Close()
		_ = term.Close()
		if addErr != nil {
			return nil, addErr
		}
		result = combined
	}
	if result == nil {
		return nil, errs.ErrNoGradient
	}
	return result, nil
}

func negBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	g, err := negateNumberTensor(gradOutput)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func negForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return negateNumberTensor(tangents[0])
}

func expBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	g, err := multiplyNumberTensors(gradOutput, output)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func expForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return multiplyNumberTensors(tangents[0], output)
}

func logBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	g, err := divideNumberTensors(gradOutput, inputs[0])
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func logForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return divideNumberTensors(tangents[0], inputs[0])
}

// equalNumberShape melaporkan apakah dua bentuk kompatibel untuk
// loop manual per-elemen pada rule backward/forward. Apply dengan
// tensor output yang menyimpang dari semantik op (bug-hunt B4)
// dapat membuat pasangan panjang berbeda masuk ke loop ini;
// guard ini mengubah panic index menjadi error.
func equalNumberShape(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func reluBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	x, _, xShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(xShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
	}
	out := make([]float64, len(g))
	for i := range g {
		if x[i] > 0 {
			out[i] = g[i]
		}
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}
