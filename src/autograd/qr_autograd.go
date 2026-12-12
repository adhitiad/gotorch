package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// QR records the reduced QR factorization A = Q*R. Gradient didukung untuk
// m >= n dengan R non-singular; bentuk lain ditolak dengan
// errs.ErrUnsupportedOperation.
func (t *Tape) QR(a *Variable) (q, r *Variable, err error) {
	if t == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	value, err := a.Value()
	if err != nil {
		return nil, nil, err
	}
	defer value.Close()
	qt, rt, err := linalg.QR(value)
	if err != nil {
		return nil, nil, err
	}
	defer qt.Close()
	defer rt.Close()
	qOp := Operation{
		Name:     "qr_q",
		Backward: qrQBackward,
		Forward:  qrQForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			qv, _, err := linalg.QR(inputs[0])
			return qv, err
		},
	}
	q, err = t.applyOperation(qOp, []*Variable{a}, qt)
	if err != nil {
		return nil, nil, err
	}
	rOp := Operation{
		Name:     "qr_r",
		Backward: qrRBackward,
		Forward:  qrRForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			_, rv, err := linalg.QR(inputs[0])
			return rv, err
		},
	}
	r, err = t.applyOperation(rOp, []*Variable{a}, rt)
	if err != nil {
		return nil, nil, err
	}
	return q, r, nil
}

// qrDecomposition mengambil ulang Q dan R dan memastikan bentuk m >= n.
func qrDecomposition(input *tensor.Tensor) (q, r []float64, dt dtype.DType, m, n int, err error) {
	qt, rt, err := linalg.QR(input)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, 0, err
	}
	defer qt.Close()
	defer rt.Close()
	qv, dt, qdims, err := readNumbers(qt)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, 0, err
	}
	rv, _, rdims, err := readNumbers(rt)
	if err != nil {
		return nil, nil, dtype.Invalid, 0, 0, err
	}
	if len(qdims) != 2 || len(rdims) != 2 || qdims[1] != rdims[0] || rdims[0] != rdims[1] {
		return nil, nil, dtype.Invalid, 0, 0, fmt.Errorf("%w: differentiable QR requires m >= n with square R", errs.ErrUnsupportedOperation)
	}
	m, n = int(qdims[0]), int(qdims[1])
	return qv, rv, dt, m, n, nil
}

// qrRightInverseTranspose menghitung M R^{-T}.
func qrRightInverseTranspose(mv []float64, rows, n int, r []float64) ([]float64, error) {
	mt := denseTranspose(mv, rows, n)
	y, err := solveUpperDense(r, n, mt, rows)
	if err != nil {
		return nil, err
	}
	return denseTranspose(y, n, rows), nil
}

// qrRightInverse menghitung M R^{-1}.
func qrRightInverse(mv []float64, rows, n int, r []float64) ([]float64, error) {
	mt := denseTranspose(mv, rows, n)
	rt := denseTranspose(r, n, n)
	w, err := solveLowerDense(rt, n, mt, rows)
	if err != nil {
		return nil, err
	}
	return denseTranspose(w, n, rows), nil
}

// orthogonalProjection menghitung (I - Q Q^T) M.
func orthogonalProjection(q []float64, m, n int, mv []float64) []float64 {
	qt := denseTranspose(q, m, n)
	inner := denseMatMul(qt, n, m, mv, n)
	projected := denseMatMul(q, m, n, inner, n)
	out := make([]float64, len(mv))
	for i := range mv {
		out[i] = mv[i] - projected[i]
	}
	return out
}

func qrQBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	q, r, dt, m, n, err := qrDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gq, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	qt := denseTranspose(q, m, n)
	g1 := denseMatMul(qt, n, m, gq, n)
	diff := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			diff[i*n+j] = g1[i*n+j] - g1[j*n+i]
		}
	}
	k1 := strictLower(diff, n)
	term := denseMatMul(q, m, n, k1, n)
	proj := orthogonalProjection(q, m, n, gq)
	for i := range term {
		term[i] += proj[i]
	}
	grad, err := qrRightInverseTranspose(term, m, n, r)
	if err != nil {
		return nil, err
	}
	gradTensor, err := numberTensor(dt, grad, int64(m), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func qrRBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	q, r, dt, m, n, err := qrDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gr, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	g3 := denseMatMul(gr, n, n, denseTranspose(r, n, n), n)
	diff := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			diff[i*n+j] = g3[i*n+j] - g3[j*n+i]
		}
	}
	k3 := strictLower(diff, n)
	inner := make([]float64, n*n)
	for i := range g3 {
		inner[i] = g3[i] - k3[i]
	}
	tmp := denseMatMul(q, m, n, inner, n)
	grad, err := qrRightInverseTranspose(tmp, m, n, r)
	if err != nil {
		return nil, err
	}
	gradTensor, err := numberTensor(dt, grad, int64(m), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

// qrTangent menghitung Z = Q^T dA R^{-1}.
func qrTangent(da, q, r []float64, m, n int) ([]float64, error) {
	qt := denseTranspose(q, m, n)
	x := denseMatMul(qt, n, m, da, n)
	xt := denseTranspose(x, n, n)
	rt := denseTranspose(r, n, n)
	zt, err := solveLowerDense(rt, n, xt, n)
	if err != nil {
		return nil, err
	}
	return denseTranspose(zt, n, n), nil
}

func qrQForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	q, r, dt, m, n, err := qrDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	z, err := qrTangent(da, q, r, m, n)
	if err != nil {
		return nil, err
	}
	omega := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			omega[i*n+j] = z[i*n+j]
			omega[j*n+i] = -z[i*n+j]
		}
	}
	dar, err := qrRightInverse(da, m, n, r)
	if err != nil {
		return nil, err
	}
	proj := orthogonalProjection(q, m, n, dar)
	dq := denseMatMul(q, m, n, omega, n)
	for i := range dq {
		dq[i] += proj[i]
	}
	return numberTensor(dt, dq, int64(m), int64(n))
}

func qrRForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	q, r, dt, m, n, err := qrDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	z, err := qrTangent(da, q, r, m, n)
	if err != nil {
		return nil, err
	}
	// Phi = dR·R^{-1} segitiga atas dengan Phi_ij = Z_ij + Z_ji untuk
	// i<j (dari Z = Ω + Phi, Ω skew-simetris): itu upper(Z) +
	// strictLower(Z)^T, BUKAN transpose strictUpper (yang menaruh
	// salinan di segitiga bawah dan merusak triangularitas dR).
	lmat := upperPart(z, n)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			lmat[i*n+j] += z[j*n+i]
		}
	}
	dr := denseMatMul(lmat, n, n, r, n)
	return numberTensor(dt, dr, int64(n), int64(n))
}
