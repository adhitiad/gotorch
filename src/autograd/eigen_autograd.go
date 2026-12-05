package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Eigen records the symmetric eigen decomposition A = V*diag(values)*V^T.
// Nilai eigen diurutkan menaik. Nilai eigen berulang tidak terdiferensiasi dan
// menghasilkan errs.ErrInvalidState saat backward/JVP.
func (t *Tape) Eigen(a *Variable) (values, vectors *Variable, err error) {
	if t == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	value, err := a.Value()
	if err != nil {
		return nil, nil, err
	}
	defer value.Close()
	ev, evec, err := linalg.Eigen(value)
	if err != nil {
		return nil, nil, err
	}
	valuesOp := Operation{
		Name:     "eigen_values",
		Backward: eigenValuesBackward,
		Forward:  eigenValuesForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			vals, vecs, err := linalg.Eigen(inputs[0])
			if err != nil {
				return nil, err
			}
			_ = vecs.Close()
			return vals, nil
		},
	}
	values, err = t.applyOperation(valuesOp, []*Variable{a}, ev)
	_ = ev.Close()
	if err != nil {
		_ = evec.Close()
		return nil, nil, err
	}
	vectorsOp := Operation{
		Name:     "eigen_vectors",
		Backward: eigenVectorsBackward,
		Forward:  eigenVectorsForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			vals, vecs, err := linalg.Eigen(inputs[0])
			if err != nil {
				return nil, err
			}
			_ = vals.Close()
			return vecs, nil
		},
	}
	vectors, err = t.applyOperation(vectorsOp, []*Variable{a}, evec)
	_ = evec.Close()
	if err != nil {
		return nil, nil, err
	}
	return values, vectors, nil
}

// eigenDecomposition mengambil ulang nilai dan vektor eigen dari input.
func eigenDecomposition(input *tensor.Tensor) ([]float64, []float64, dtype.DType, int, error) {
	vals, vecs, err := linalg.Eigen(input)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, err
	}
	defer vals.Close()
	defer vecs.Close()
	vv, dt, vdims, err := readNumbers(vals)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, err
	}
	mm, _, mdims, err := readNumbers(vecs)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, err
	}
	if len(vdims) != 1 || len(mdims) != 2 || mdims[0] != mdims[1] || mdims[0] != vdims[0] {
		return nil, nil, dtype.Invalid, 0, errs.ErrInvalidShape
	}
	return vv, mm, dt, int(vdims[0]), nil
}

// eigenGapFactor memvalidasi pemisahan nilai eigen dan mengembalikan 1/(λj-λi).
func eigenGapFactor(values []float64, n int, dt dtype.DType) ([]float64, error) {
	scale := 0.0
	for _, v := range values {
		a := v
		if a < 0 {
			a = -a
		}
		if a > scale {
			scale = a
		}
	}
	tolerance := 1e-12 * scale
	if dt == dtype.Float32 {
		tolerance = 1e-6 * scale
	}
	f := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			diff := values[j] - values[i]
			if diff <= tolerance && diff >= -tolerance {
				return nil, fmt.Errorf("%w: repeated eigenvalues are not differentiable", errs.ErrInvalidState)
			}
			f[i*n+j] = 1 / diff
		}
	}
	return f, nil
}

func eigenValuesBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	_, vectors, dt, n, err := eigenDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gv, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if len(gdims) != 1 || gdims[0] != int64(n) {
		return nil, errs.ErrGradientShapeMismatch
	}
	scaled := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			scaled[i*n+j] = vectors[i*n+j] * gv[j]
		}
	}
	grad := denseMatMul(scaled, n, n, denseTranspose(vectors, n, n), n)
	gradTensor, err := numberTensor(dt, grad, int64(n), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func eigenVectorsBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	values, vectors, dt, n, err := eigenDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	f, err := eigenGapFactor(values, n, dt)
	if err != nil {
		return nil, err
	}
	gv, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	vt := denseTranspose(vectors, n, n)
	g := denseMatMul(vt, n, n, gv, n)
	coefficient := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			coefficient[i*n+j] = 0.5 * (g[i*n+j] - g[j*n+i]) * f[i*n+j]
		}
	}
	grad := denseMatMul(denseMatMul(vectors, n, n, coefficient, n), n, n, vt, n)
	gradTensor, err := numberTensor(dt, grad, int64(n), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func eigenValuesForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	_, vectors, dt, n, err := eigenDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	vt := denseTranspose(vectors, n, n)
	m := denseMatMul(denseMatMul(vt, n, n, da, n), n, n, vectors, n)
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = m[i*n+i]
	}
	return numberTensor(dt, out, int64(n))
}

func eigenVectorsForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	values, vectors, dt, n, err := eigenDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	f, err := eigenGapFactor(values, n, dt)
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	vt := denseTranspose(vectors, n, n)
	m := denseMatMul(denseMatMul(vt, n, n, da, n), n, n, vectors, n)
	omega := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i != j {
				omega[i*n+j] = f[i*n+j] * m[i*n+j]
			}
		}
	}
	dv := denseMatMul(vectors, n, n, omega, n)
	return numberTensor(dt, dv, int64(n), int64(n))
}
