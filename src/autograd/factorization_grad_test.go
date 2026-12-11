package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func factorizationInput(t *testing.T, dt dtype.DType, shape []int64, values []float64) *tensor.Tensor {
	t.Helper()
	input := gradcheckTensor(t, dt, shape, func(i int) float64 { return values[i] })
	return input
}

// symmetrizeVariable membentuk (v + v^T)/2 agar finite difference tetap berada
// di domain matriks simetris yang dibutuhkan Cholesky/Eigen.
func symmetrizeVariable(tape *Tape, v *Variable, dt dtype.DType) (*Variable, error) {
	transposed, err := tape.Transpose(v, 1, 0)
	if err != nil {
		return nil, err
	}
	summed, err := tape.Add(v, transposed)
	if err != nil {
		return nil, err
	}
	halfTensor, err := numberTensor(dt, []float64{0.5})
	if err != nil {
		return nil, err
	}
	defer halfTensor.Close()
	half, err := tape.NewVariable(halfTensor, false)
	if err != nil {
		return nil, err
	}
	return tape.Mul(summed, half)
}

func TestGradcheckCholesky(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			values := []float64{4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2}
			input := factorizationInput(t, dt, []int64{3, 3}, values)
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				symmetric, err := symmetrizeVariable(tape, v, dt)
				if err != nil {
					return nil, err
				}
				l, err := tape.Cholesky(symmetric)
				if err != nil {
					return nil, err
				}
				lv, err := l.Value()
				if err != nil {
					return nil, err
				}
				defer lv.Close()
				metadata, err := lv.Metadata()
				if err != nil {
					return nil, err
				}
				n, err := metadata.Numel()
				if err != nil {
					return nil, err
				}
				weights := make([]float64, n)
				for i := range weights {
					weights[i] = 0.5 + float64(i)*0.25
				}
				weightTensor, err := numberTensor(dt, weights, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer weightTensor.Close()
				weight, err := tape.NewVariable(weightTensor, false)
				if err != nil {
					return nil, err
				}
				product, err := tape.Mul(l, weight)
				if err != nil {
					return nil, err
				}
				return tape.Sum(product)
			})
		})
	}
}

func TestGradcheckEigen(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			values := []float64{2, 1, 0.3, 1, 3, 0.4, 0.3, 0.4, 1.5}
			input := factorizationInput(t, dt, []int64{3, 3}, values)
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				symmetric, err := symmetrizeVariable(tape, v, dt)
				if err != nil {
					return nil, err
				}
				eigenvalues, eigenvectors, err := tape.Eigen(symmetric)
				if err != nil {
					return nil, err
				}
				valueWeights, err := numberTensor(dt, []float64{0.7, -1.1, 0.4}, int64(3))
				if err != nil {
					return nil, err
				}
				defer valueWeights.Close()
				vectorWeights, err := numberTensor(dt, []float64{0.2, -0.3, 0.5, 0.1, 0.6, -0.4, 0.8, 0.9, -0.2}, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer vectorWeights.Close()
				vw, err := tape.NewVariable(valueWeights, false)
				if err != nil {
					return nil, err
				}
				mw, err := tape.NewVariable(vectorWeights, false)
				if err != nil {
					return nil, err
				}
				scaledValues, err := tape.Mul(eigenvalues, vw)
				if err != nil {
					return nil, err
				}
				scaledVectors, err := tape.Mul(eigenvectors, mw)
				if err != nil {
					return nil, err
				}
				sumValues, err := tape.Sum(scaledValues)
				if err != nil {
					return nil, err
				}
				sumVectors, err := tape.Sum(scaledVectors)
				if err != nil {
					return nil, err
				}
				return tape.Add(sumValues, sumVectors)
			})
		})
	}
}

func TestGradcheckLU(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			values := []float64{4, 3, 6, 3, 1, 2, 2, 5, 7}
			input := factorizationInput(t, dt, []int64{3, 3}, values)
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				l, u, _, err := tape.LU(v)
				if err != nil {
					return nil, err
				}
				lWeightTensor, err := numberTensor(dt, []float64{0.3, -0.2, 0.5, 0.7, -0.4, 0.1, 0.2, 0.6, -0.8}, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer lWeightTensor.Close()
				uWeightTensor, err := numberTensor(dt, []float64{0.5, 0.1, -0.3, 0.2, -0.6, 0.4, 0.9, 0.3, -0.1}, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer uWeightTensor.Close()
				lw, err := tape.NewVariable(lWeightTensor, false)
				if err != nil {
					return nil, err
				}
				uw, err := tape.NewVariable(uWeightTensor, false)
				if err != nil {
					return nil, err
				}
				scaledL, err := tape.Mul(l, lw)
				if err != nil {
					return nil, err
				}
				scaledU, err := tape.Mul(u, uw)
				if err != nil {
					return nil, err
				}
				sumL, err := tape.Sum(scaledL)
				if err != nil {
					return nil, err
				}
				sumU, err := tape.Sum(scaledU)
				if err != nil {
					return nil, err
				}
				return tape.Add(sumL, sumU)
			})
		})
	}
}

func TestGradcheckQR(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			values := []float64{1, 2, 3, 4, 5, 6, 7, 8, 10, 1, 0, 2}
			input := factorizationInput(t, dt, []int64{4, 3}, values)
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				q, r, err := tape.QR(v)
				if err != nil {
					return nil, err
				}
				qWeightTensor, err := numberTensor(dt, []float64{0.2, -0.3, 0.5, 0.1, 0.6, -0.4, 0.8, 0.9, -0.2, 0.7, 0.3, -0.5}, int64(4), int64(3))
				if err != nil {
					return nil, err
				}
				defer qWeightTensor.Close()
				rWeightTensor, err := numberTensor(dt, []float64{0.4, -0.1, 0.6, 0.3, 0.8, -0.2, 0.5, 0.9, -0.7}, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer rWeightTensor.Close()
				qw, err := tape.NewVariable(qWeightTensor, false)
				if err != nil {
					return nil, err
				}
				rw, err := tape.NewVariable(rWeightTensor, false)
				if err != nil {
					return nil, err
				}
				scaledQ, err := tape.Mul(q, qw)
				if err != nil {
					return nil, err
				}
				scaledR, err := tape.Mul(r, rw)
				if err != nil {
					return nil, err
				}
				sumQ, err := tape.Sum(scaledQ)
				if err != nil {
					return nil, err
				}
				sumR, err := tape.Sum(scaledR)
				if err != nil {
					return nil, err
				}
				return tape.Add(sumQ, sumR)
			})
		})
	}
}

// SVD pada dimensi kosong (n=0) tidak boleh panic di backward/JVP
// gap factor; forward dan backward atasnya adalah no-op bernilai nol.
func TestSVDEmptyBackwardNoPanic(t *testing.T) {
	input := factorizationInput(t, dtype.Float64, []int64{3, 0}, []float64{})
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	v, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatalf("NewVariable: %v", err)
	}
	u, _, _, err := tape.SVD(v)
	if err != nil {
		t.Fatalf("SVD kosong forward: %v", err)
	}
	loss, err := tape.Sum(u)
	if err != nil {
		t.Fatalf("Sum: %v", err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatalf("Backward SVD kosong: %v", err)
	}
}

func TestGradcheckSVD(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String(), func(t *testing.T) {
			values := []float64{1, 2, 3, 4, 5, 6, 7, 8, 10, 1, 0, 2}
			input := factorizationInput(t, dt, []int64{4, 3}, values)
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				u, s, vt, err := tape.SVD(v)
				if err != nil {
					return nil, err
				}
				uWeightTensor, err := numberTensor(dt, []float64{0.2, -0.3, 0.5, 0.1, 0.6, -0.4, 0.8, 0.9, -0.2, 0.7, 0.3, -0.5}, int64(4), int64(3))
				if err != nil {
					return nil, err
				}
				defer uWeightTensor.Close()
				sWeightTensor, err := numberTensor(dt, []float64{0.4, -0.9, 0.7}, int64(3))
				if err != nil {
					return nil, err
				}
				defer sWeightTensor.Close()
				vtWeightTensor, err := numberTensor(dt, []float64{0.3, -0.1, 0.6, 0.5, 0.8, -0.2, 0.9, 0.4, -0.7}, int64(3), int64(3))
				if err != nil {
					return nil, err
				}
				defer vtWeightTensor.Close()
				uw, err := tape.NewVariable(uWeightTensor, false)
				if err != nil {
					return nil, err
				}
				sw, err := tape.NewVariable(sWeightTensor, false)
				if err != nil {
					return nil, err
				}
				vtw, err := tape.NewVariable(vtWeightTensor, false)
				if err != nil {
					return nil, err
				}
				scaledU, err := tape.Mul(u, uw)
				if err != nil {
					return nil, err
				}
				scaledS, err := tape.Mul(s, sw)
				if err != nil {
					return nil, err
				}
				scaledVT, err := tape.Mul(vt, vtw)
				if err != nil {
					return nil, err
				}
				sumU, err := tape.Sum(scaledU)
				if err != nil {
					return nil, err
				}
				sumS, err := tape.Sum(scaledS)
				if err != nil {
					return nil, err
				}
				sumVT, err := tape.Sum(scaledVT)
				if err != nil {
					return nil, err
				}
				partial, err := tape.Add(sumU, sumS)
				if err != nil {
					return nil, err
				}
				return tape.Add(partial, sumVT)
			})
		})
	}
}

func TestGradcheckLeastSquares(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		dt := dt
		t.Run(dt.String()+"/matrix", func(t *testing.T) {
			aValues := []float64{1, 0, 1, 1, 1, 2, 1, 3}
			input := factorizationInput(t, dt, []int64{4, 2}, aValues)
			defer input.Close()
			// Residual sengaja tidak nol: b tidak berada di column space A.
			bValues := []float64{1, 2.5, 1.5, 3.2}
			bTensor := gradcheckTensor(t, dt, []int64{4}, func(i int) float64 { return bValues[i] })
			defer bTensor.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				b, err := tape.NewVariable(bTensor, false)
				if err != nil {
					return nil, err
				}
				x, err := tape.LeastSquares(v, b)
				if err != nil {
					return nil, err
				}
				weights, err := numberTensor(dt, []float64{0.3, -0.7}, int64(2))
				if err != nil {
					return nil, err
				}
				defer weights.Close()
				w, err := tape.NewVariable(weights, false)
				if err != nil {
					return nil, err
				}
				scaled, err := tape.Mul(x, w)
				if err != nil {
					return nil, err
				}
				return tape.Sum(scaled)
			})
		})
		t.Run(dt.String()+"/rhs", func(t *testing.T) {
			aTensor := gradcheckTensor(t, dt, []int64{4, 2}, func(i int) float64 {
				return []float64{1, 0, 1, 1, 1, 2, 1, 3}[i]
			})
			defer aTensor.Close()
			input := gradcheckTensor(t, dt, []int64{4}, func(i int) float64 { return []float64{1, 2.5, 1.5, 3.2}[i] })
			defer input.Close()
			runGradcheckOp(t, dt, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
				a, err := tape.NewVariable(aTensor, false)
				if err != nil {
					return nil, err
				}
				x, err := tape.LeastSquares(a, v)
				if err != nil {
					return nil, err
				}
				weights, err := numberTensor(dt, []float64{0.3, -0.7}, int64(2))
				if err != nil {
					return nil, err
				}
				defer weights.Close()
				w, err := tape.NewVariable(weights, false)
				if err != nil {
					return nil, err
				}
				scaled, err := tape.Mul(x, w)
				if err != nil {
					return nil, err
				}
				return tape.Sum(scaled)
			})
		})
	}
}
