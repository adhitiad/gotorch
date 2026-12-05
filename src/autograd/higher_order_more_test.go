package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestHessianMatchesFiniteDifference(t *testing.T) {
	cases := []struct {
		name   string
		values []float64
		dims   []int64
		build  func(*Tape, *Variable) (*Variable, error)
	}{
		{
			name:   "mixed_dense",
			values: []float64{0.4, -0.6, 0.9, 0.2},
			dims:   []int64{4},
			build: func(tape *Tape, v *Variable) (*Variable, error) {
				e, err := tape.Exp(v)
				if err != nil {
					return nil, err
				}
				s, err := tape.Sigmoid(v)
				if err != nil {
					return nil, err
				}
				product, err := tape.Mul(e, s)
				if err != nil {
					return nil, err
				}
				return tape.Sum(product)
			},
		},
		{
			name:   "matmul_quadratic",
			values: []float64{0.5, -0.3, 0.8, 0.1},
			dims:   []int64{2, 2},
			build: func(tape *Tape, v *Variable) (*Variable, error) {
				wTensor, err := numberTensor(dtype.Float64, []float64{1, -2, 0.5, 1.5}, 2, 2)
				if err != nil {
					return nil, err
				}
				w, err := tape.NewVariable(wTensor, false)
				if err != nil {
					return nil, err
				}
				projected, err := tape.MatMul(v, w)
				if err != nil {
					return nil, err
				}
				squared, err := tape.Mul(projected, projected)
				if err != nil {
					return nil, err
				}
				return tape.Sum(squared)
			},
		},
		{
			name:   "mean_axis_broadcast",
			values: []float64{0.2, -0.5, 1.1, 0.7, -0.2, 0.4},
			dims:   []int64{2, 3},
			build: func(tape *Tape, v *Variable) (*Variable, error) {
				mean, err := tape.MeanAxis(v, 1, true)
				if err != nil {
					return nil, err
				}
				scaled, err := tape.Mul(mean, mean)
				if err != nil {
					return nil, err
				}
				return tape.Sum(scaled)
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			leaf := higherOrderInput(t, tc.values, tc.dims...)
			got := hessianOf(t, leaf, tc.dims, tc.build)
			want := finiteDifferenceHessian(t, tc.values, tc.dims, tc.build)
			compareHessian(t, tc.name, got, want, 5e-5)
		})
	}
}

func TestHessianVectorProduct(t *testing.T) {
	leaf := higherOrderInput(t, []float64{0.3, -1.2, 0.7}, 3)
	tape := leaf.tape
	loss, err := func() (*Variable, error) {
		e, err := tape.Exp(leaf)
		if err != nil {
			return nil, err
		}
		cubed, err := tape.Mul(leaf, leaf)
		if err != nil {
			return nil, err
		}
		inner, err := tape.Mul(cubed, leaf)
		if err != nil {
			return nil, err
		}
		sumInner, err := tape.Sum(inner)
		if err != nil {
			return nil, err
		}
		sumExp, err := tape.Sum(e)
		if err != nil {
			return nil, err
		}
		return tape.Add(sumInner, sumExp)
	}()
	if err != nil {
		t.Fatal(err)
	}
	hessianTensor, err := tape.Hessian(context.Background(), loss, leaf)
	if err != nil {
		t.Fatal(err)
	}
	defer hessianTensor.Close()
	hessian, _, _, err := readNumbers(hessianTensor)
	if err != nil {
		t.Fatal(err)
	}
	vector, err := numberTensor(dtype.Float64, []float64{0.5, -0.25, 1.5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer vector.Close()
	product, err := tape.HessianVectorProduct(context.Background(), loss, leaf, vector)
	if err != nil {
		t.Fatal(err)
	}
	defer product.Close()
	got, _, _, err := readNumbers(product)
	if err != nil {
		t.Fatal(err)
	}
	vv, _, _, err := readNumbers(vector)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, 3)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			want[i] += hessian[i*3+j] * vv[j]
		}
	}
	compareHessian(t, "H*v", got, want, 1e-10)
}

func TestGraphBackwardFirstOrderParity(t *testing.T) {
	values := []float64{0.4, -0.6, 0.9, 0.2, 1.1, -0.3}
	dims := []int64{2, 3}
	build := func(tape *Tape, v *Variable) (*Variable, error) {
		e, err := tape.Exp(v)
		if err != nil {
			return nil, err
		}
		s, err := tape.Sigmoid(v)
		if err != nil {
			return nil, err
		}
		product, err := tape.Mul(e, s)
		if err != nil {
			return nil, err
		}
		return tape.Sum(product)
	}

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
	g, gradients, _, err := tape.gradientGraph(context.Background(), loss)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gradient := gradients[leaf.id]
	if gradient == nil {
		t.Fatal("missing gradient for leaf")
	}
	// Parity orde satu: bandingkan nilai gradien pada graf, bukan turunannya.
	graphGrad, err := gradient.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer graphGrad.Close()
	got, _, _, err := readNumbers(graphGrad)
	if err != nil {
		t.Fatal(err)
	}
	want := firstOrderGradient(t, values, dims, build)
	compareHessian(t, "graph-vs-backward", got, want, 1e-10)
}

func TestHigherOrderRejectsUnsupportedOperations(t *testing.T) {
	leaf := higherOrderInput(t, []float64{1, 2}, 2)
	tape := leaf.tape
	joined, err := tape.Concat([]*Variable{leaf, leaf}, 0)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(joined)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tape.Hessian(context.Background(), loss, leaf); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("concat hessian = %v, want ErrUnsupportedOperation", err)
	}
}

func TestHessianRejectsNonScalarTarget(t *testing.T) {
	leaf := higherOrderInput(t, []float64{1, 2}, 2)
	tape := leaf.tape
	target, err := tape.Mul(leaf, leaf)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tape.Hessian(context.Background(), target, leaf); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-scalar hessian = %v, want ErrInvalidShape", err)
	}
}
