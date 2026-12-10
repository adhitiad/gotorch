package autograd

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func higherOrderInput(t *testing.T, values []float64, dims ...int64) *Variable {
	t.Helper()
	tn, err := numberTensor(dtype.Float64, values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tn.Close() })
	tape := NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	leaf, err := tape.NewVariable(tn, true)
	if err != nil {
		t.Fatal(err)
	}
	return leaf
}

func hessianOf(t *testing.T, leaf *Variable, dims []int64, build func(*Tape, *Variable) (*Variable, error)) []float64 {
	t.Helper()
	tape := leaf.tape
	loss, err := build(tape, leaf)
	if err != nil {
		t.Fatal(err)
	}
	hessian, err := tape.Hessian(context.Background(), loss, leaf)
	if err != nil {
		t.Fatal(err)
	}
	defer hessian.Close()
	values, _, hdims, err := readNumbers(hessian)
	if err != nil {
		t.Fatal(err)
	}
	n, err := checkedNumel(dims)
	if err != nil {
		t.Fatal(err)
	}
	if len(hdims) != 2 || hdims[0] != n || hdims[1] != n {
		t.Fatalf("hessian dims = %v, want [%d %d]", hdims, n, n)
	}
	return values
}

func firstOrderGradient(t *testing.T, values []float64, dims []int64, build func(*Tape, *Variable) (*Variable, error)) []float64 {
	t.Helper()
	tn, err := numberTensor(dtype.Float64, values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	defer tn.Close()
	tape := NewTape()
	defer tape.Close()
	leaf, err := tape.NewVariable(tn, true)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := build(tape, leaf)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	gradient, err := leaf.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradient.Close()
	out, _, _, err := readNumbers(gradient)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// finiteDifferenceHessian membentuk Hessian dari beda hingga gradien orde satu.
func finiteDifferenceHessian(t *testing.T, values []float64, dims []int64, build func(*Tape, *Variable) (*Variable, error)) []float64 {
	t.Helper()
	total, err := checkedNumel(dims)
	if err != nil {
		t.Fatal(err)
	}
	n := int(total)
	out := make([]float64, n*n)
	const step = 1e-6
	for j := 0; j < n; j++ {
		plus := append([]float64(nil), values...)
		minus := append([]float64(nil), values...)
		plus[j] += step
		minus[j] -= step
		gPlus := firstOrderGradient(t, plus, dims, build)
		gMinus := firstOrderGradient(t, minus, dims, build)
		for i := 0; i < n; i++ {
			out[i*n+j] = (gPlus[i] - gMinus[i]) / (2 * step)
		}
	}
	return out
}

func compareHessian(t *testing.T, name string, got, want []float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		limit := tolerance * math.Max(1, math.Abs(want[i]))
		if math.Abs(got[i]-want[i]) > limit {
			t.Fatalf("%s[%d]: hessian=%g reference=%g", name, i, got[i], want[i])
		}
	}
}

func TestHessianQuadratic(t *testing.T) {
	leaf := higherOrderInput(t, []float64{0.3, -1.2}, 2)
	got := hessianOf(t, leaf, []int64{2}, func(tape *Tape, v *Variable) (*Variable, error) {
		squared, err := tape.Mul(v, v)
		if err != nil {
			return nil, err
		}
		return tape.Sum(squared)
	})
	compareHessian(t, "sum(x^2)", got, []float64{2, 0, 0, 2}, 1e-10)
}

func TestHessianAnalyticCubic(t *testing.T) {
	values := []float64{0.7, -0.4}
	leaf := higherOrderInput(t, values, 2)
	got := hessianOf(t, leaf, []int64{2}, func(tape *Tape, v *Variable) (*Variable, error) {
		// x0 = sum(v * [1,0]), x1 = sum(v * [0,1]): hanya memakai op yang
		// punya graph rule di scope v1.
		mask0, err := numberTensor(dtype.Float64, []float64{1, 0}, 2)
		if err != nil {
			return nil, err
		}
		defer mask0.Close()
		mask1, err := numberTensor(dtype.Float64, []float64{0, 1}, 2)
		if err != nil {
			return nil, err
		}
		defer mask1.Close()
		m0, err := tape.NewVariable(mask0, false)
		if err != nil {
			return nil, err
		}
		m1, err := tape.NewVariable(mask1, false)
		if err != nil {
			return nil, err
		}
		p0, err := tape.Mul(v, m0)
		if err != nil {
			return nil, err
		}
		p1, err := tape.Mul(v, m1)
		if err != nil {
			return nil, err
		}
		x0, err := tape.Sum(p0)
		if err != nil {
			return nil, err
		}
		x1, err := tape.Sum(p1)
		if err != nil {
			return nil, err
		}
		x0Squared, err := tape.Mul(x0, x0)
		if err != nil {
			return nil, err
		}
		return tape.Mul(x0Squared, x1)
	})
	x0, x1 := values[0], values[1]
	compareHessian(t, "x0^2*x1", got, []float64{2 * x1, 2 * x0, 2 * x0, 0}, 1e-10)
}

func TestHessianElementwise(t *testing.T) {
	values := []float64{0.3, -0.8, 1.1}
	leaf := higherOrderInput(t, values, 3)
	expHessian := hessianOf(t, leaf, []int64{3}, func(tape *Tape, v *Variable) (*Variable, error) {
		e, err := tape.Exp(v)
		if err != nil {
			return nil, err
		}
		return tape.Sum(e)
	})
	want := make([]float64, 9)
	for i, v := range values {
		want[i*3+i] = math.Exp(v)
	}
	compareHessian(t, "sum(exp)", expHessian, want, 1e-9)

	tanhLeaf := higherOrderInput(t, values, 3)
	tanhHessian := hessianOf(t, tanhLeaf, []int64{3}, func(tape *Tape, v *Variable) (*Variable, error) {
		th, err := tape.Tanh(v)
		if err != nil {
			return nil, err
		}
		return tape.Sum(th)
	})
	for i, v := range values {
		th := math.Tanh(v)
		// Turunan kedua tanh: -2*tanh*(1-tanh^2).
		want[i*3+i] = -2 * th * (1 - th*th)
	}
	for i := range want {
		if i%4 != 0 {
			want[i] = 0
		}
	}
	compareHessian(t, "sum(tanh)", tanhHessian, want, 1e-8)
}
