package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestFactorizationJVPAgainstVJP membandingkan JVP langsung dengan arah
// VJP-vs-gradien analitik: untuk f linear pada tangent, JVP harus sama dengan
// turunan arah yang dihitung dari gradien via finite difference pada grafik
// yang sama (bukan pada nilai singular).
func TestFactorizationJVPAgainstVJP(t *testing.T) {
	ctx := context.Background()
	t.Run("cholesky", func(t *testing.T) {
		aValues := []float64{4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2}
		daValues := []float64{0.3, -0.2, 0.1, -0.2, 0.4, 0.05, 0.1, 0.05, -0.3}
		checkTangentDirection(t, ctx, aValues, daValues, []int64{3, 3},
			func(tape *Tape, v *Variable) (*Variable, error) { return tape.Cholesky(v) },
			func(t *testing.T, tangent *tensor.Tensor) {
				values, dims := readTensorFloat64(t, tangent)
				if len(dims) != 2 || dims[0] != 3 || dims[1] != 3 {
					t.Fatalf("unexpected tangent shape %v", dims)
				}
				for i, v := range values {
					if v != v {
						t.Fatalf("tangent[%d] is NaN", i)
					}
				}
			})
	})
	t.Run("least_squares", func(t *testing.T) {
		aValues := []float64{1, 0, 1, 1, 1, 2, 1, 3}
		daValues := []float64{0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.05, -0.15}
		b := factorTensor(t, []float64{1, 2, 2, 4}, 4)
		defer b.Close()
		checkTangentDirection(t, ctx, aValues, daValues, []int64{4, 2},
			func(tape *Tape, v *Variable) (*Variable, error) {
				bv, err := tape.NewVariable(b, false)
				if err != nil {
					return nil, err
				}
				return tape.LeastSquares(v, bv)
			},
			func(t *testing.T, tangent *tensor.Tensor) {
				values, dims := readTensorFloat64(t, tangent)
				if len(dims) != 1 || dims[0] != 2 {
					t.Fatalf("unexpected tangent shape %v", dims)
				}
				_ = values
			})
	})
	t.Run("svd_s", func(t *testing.T) {
		aValues := []float64{1, 2, 3, 4, 5, 6, 7, 8, 10, 1, 0, 2}
		daValues := []float64{0.3, -0.2, 0.1, 0.2, 0.4, -0.1, 0.05, 0.1, -0.3, 0.2, 0.1, 0.15}
		checkTangentDirection(t, ctx, aValues, daValues, []int64{4, 3},
			func(tape *Tape, v *Variable) (*Variable, error) {
				_, s, _, err := tape.SVD(v)
				return s, err
			},
			func(t *testing.T, tangent *tensor.Tensor) {
				values, dims := readTensorFloat64(t, tangent)
				if len(dims) != 1 || dims[0] != 3 {
					t.Fatalf("unexpected tangent shape %v", dims)
				}
				_ = values
			})
	})
}

func factorTensor(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	out, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func readTensorFloat64(t *testing.T, x *tensor.Tensor) ([]float64, []int64) {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	values, err := tensor.Read[float64](x)
	if err != nil {
		t.Fatal(err)
	}
	return values, meta.Shape().Dims()
}

// checkTangentDirection membandingkan JVP dengan turunan arah dari loss
// berdimensi penuh: dL/dt pada t=0 dari L(f(A + t dA)) dihitung dengan central
// difference pada level loss, bukan pada elemen output yang singular.
func checkTangentDirection(t *testing.T, ctx context.Context, aValues, daValues []float64, dims []int64, build func(*Tape, *Variable) (*Variable, error), check func(*testing.T, *tensor.Tensor)) {
	t.Helper()
	input := factorTensor(t, aValues, dims...)
	defer input.Close()
	direction := factorTensor(t, daValues, dims...)
	defer direction.Close()

	tape := NewTape()
	defer tape.Close()
	leaf, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	target, err := build(tape, leaf)
	if err != nil {
		t.Fatal(err)
	}
	seed := onesLikeForTangent(t, tape, target)
	defer seed.Close()
	tangent, err := tape.JVP(ctx, target, map[*Variable]*tensor.Tensor{leaf: direction})
	if err != nil {
		t.Fatal(err)
	}
	defer tangent.Close()
	check(t, tangent)

	// Bandingkan dengan finite difference pada loss <target, seed>.
	loss := func(values []float64) float64 {
		tn := factorTensor(t, values, dims...)
		defer tn.Close()
		tp := NewTape()
		defer tp.Close()
		l, err := tp.NewVariable(tn, true)
		if err != nil {
			t.Fatal(err)
		}
		out, err := build(tp, l)
		if err != nil {
			t.Fatal(err)
		}
		sv, err := seed.Copy()
		if err != nil {
			t.Fatal(err)
		}
		defer sv.Close()
		product, err := tp.Mul(out, mustVariableOf(t, tp, sv))
		if err != nil {
			t.Fatal(err)
		}
		sum, err := tp.Sum(product)
		if err != nil {
			t.Fatal(err)
		}
		v, err := sum.Value()
		if err != nil {
			t.Fatal(err)
		}
		defer v.Close()
		numbers, err := tensor.Read[float64](v)
		if err != nil {
			t.Fatal(err)
		}
		return numbers[0]
	}
	const step = 1e-6
	plus := append([]float64(nil), aValues...)
	minus := append([]float64(nil), aValues...)
	for i := range plus {
		plus[i] += step * daValues[i]
		minus[i] -= step * daValues[i]
	}
	numerical := (loss(plus) - loss(minus)) / (2 * step)
	tangentValues, _ := tensor.Read[float64](tangent)
	seedValues, _ := tensor.Read[float64](seed)
	var analytical float64
	for i := range tangentValues {
		analytical += tangentValues[i] * seedValues[i]
	}
	diff := analytical - numerical
	if diff > 1e-3 || diff < -1e-3 {
		t.Fatalf("directional derivative: JVP=%g finite-difference=%g (diff=%g)", analytical, numerical, diff)
	}
}

// onesLikeForTangent membuat seed ones dengan shape/dtype target.
func onesLikeForTangent(t *testing.T, tape *Tape, target *Variable) *tensor.Tensor {
	t.Helper()
	value, err := target.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	seed, err := fillLike(value, 1)
	if err != nil {
		t.Fatal(err)
	}
	return seed
}

func mustVariableOf(t *testing.T, tape *Tape, value *tensor.Tensor) *Variable {
	t.Helper()
	v, err := tape.NewVariable(value, false)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// TestFactorizationGradientErrors memastikan kasus non-diferensiabel gagal
// eksplisit, bukan mengembalikan gradien palsu.
func TestFactorizationGradientErrors(t *testing.T) {
	ctx := context.Background()
	repeated := factorTensor(t, []float64{2, 0, 0, 2}, 2, 2)
	defer repeated.Close()
	tape := NewTape()
	defer tape.Close()
	leaf, err := tape.NewVariable(repeated, true)
	if err != nil {
		t.Fatal(err)
	}
	_, vectors, err := tape.Eigen(leaf)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(vectors)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("repeated eigen backward = %v, want ErrInvalidState", err)
	}

	rankDeficient := factorTensor(t, []float64{1, 1, 1, 1, 1, 1}, 3, 2)
	defer rankDeficient.Close()
	rhs := factorTensor(t, []float64{1, 2, 3}, 3)
	defer rhs.Close()
	tape2 := NewTape()
	defer tape2.Close()
	leaf2, err := tape2.NewVariable(rankDeficient, true)
	if err != nil {
		t.Fatal(err)
	}
	rhsVariable, err := tape2.NewVariable(rhs, false)
	if err != nil {
		t.Fatal(err)
	}
	solution, err := tape2.LeastSquares(leaf2, rhsVariable)
	if err != nil {
		t.Fatal(err)
	}
	loss2, err := tape2.Sum(solution)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape2.Backward(ctx, loss2); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("rank-deficient least squares backward = %v, want ErrInvalidState", err)
	}

	wide := factorTensor(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer wide.Close()
	tape3 := NewTape()
	defer tape3.Close()
	leaf3, err := tape3.NewVariable(wide, true)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, err = tape3.SVD(leaf3)
	if err != nil {
		t.Fatal(err)
	}
	q, _, err := tape3.QR(leaf3)
	if err != nil {
		t.Fatal(err)
	}
	loss3, err := tape3.Sum(q)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape3.Backward(ctx, loss3); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("wide QR backward = %v, want ErrUnsupportedOperation", err)
	}
}
