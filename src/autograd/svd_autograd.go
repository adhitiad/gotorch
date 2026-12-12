package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SVD records the reduced singular value decomposition A = U*diag(S)*V^T.
// Gradient didukung untuk m >= n dengan seluruh singular value positif dan
// tidak berulang; kasus lain ditolak dengan errs.ErrUnsupportedOperation atau
// errs.ErrInvalidState.
func (t *Tape) SVD(a *Variable) (u, s, vt *Variable, err error) {
	if t == nil {
		return nil, nil, nil, errs.ErrInvalidArgument
	}
	value, err := a.Value()
	if err != nil {
		return nil, nil, nil, err
	}
	defer value.Close()
	ut, st, vtt, err := linalg.SVD(value)
	if err != nil {
		return nil, nil, nil, err
	}
	defer ut.Close()
	defer st.Close()
	defer vtt.Close()
	uOp := Operation{
		Name:     "svd_u",
		Backward: svdUBackward,
		Forward:  svdUForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			uv, _, _, err := linalg.SVD(inputs[0])
			return uv, err
		},
	}
	u, err = t.applyOperation(uOp, []*Variable{a}, ut)
	if err != nil {
		return nil, nil, nil, err
	}
	sOp := Operation{
		Name:     "svd_s",
		Backward: svdSBackward,
		Forward:  svdSForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			_, sv, _, err := linalg.SVD(inputs[0])
			return sv, err
		},
	}
	s, err = t.applyOperation(sOp, []*Variable{a}, st)
	if err != nil {
		return nil, nil, nil, err
	}
	vtOp := Operation{
		Name:     "svd_vt",
		Backward: svdVTBackward,
		Forward:  svdVTForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			_, _, vtv, err := linalg.SVD(inputs[0])
			return vtv, err
		},
	}
	vt, err = t.applyOperation(vtOp, []*Variable{a}, vtt)
	if err != nil {
		return nil, nil, nil, err
	}
	return u, s, vt, nil
}

// svdDecomposition mengambil ulang SVD dan memvalidasi bentuk m >= n.
func svdDecomposition(input *tensor.Tensor) (u, s, vt []float64, dt dtype.DType, m, n int, err error) {
	ut, st, vtt, err := linalg.SVD(input)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, 0, err
	}
	defer ut.Close()
	defer st.Close()
	defer vtt.Close()
	uv, dt, udims, err := readNumbers(ut)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, 0, err
	}
	sv, _, sdims, err := readNumbers(st)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, 0, err
	}
	vv, _, vdims, err := readNumbers(vtt)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, 0, err
	}
	if len(udims) != 2 || len(vdims) != 2 || len(sdims) != 1 {
		return nil, nil, nil, dtype.Invalid, 0, 0, errs.ErrInvalidShape
	}
	m, n = int(udims[0]), int(udims[1])
	if m < n {
		return nil, nil, nil, dtype.Invalid, 0, 0, fmt.Errorf("%w: differentiable SVD requires m >= n", errs.ErrUnsupportedOperation)
	}
	if int(vdims[0]) != n || int(vdims[1]) != n || int(sdims[0]) != n || int(udims[1]) != n {
		return nil, nil, nil, dtype.Invalid, 0, 0, errs.ErrInvalidShape
	}
	return uv, sv, vv, dt, m, n, nil
}

// svdValidateGaps memvalidasi singular value untuk gradien SVD:
// semuanya positif (relatif terhadap toleransi) dan terpisah satu sama
// lain. Singular value nol/kecil yang lolos sebelumnya menghasilkan
// NaN senyap lewat pembagian 0/0 pada suku komplementer; kontrak
// Tape.SVD memang mensyaratkan singular value positif semua.
func svdValidateGaps(s []float64, n int, dt dtype.DType) error {
	if n == 0 {
		return nil
	}
	scale := s[0]
	if scale <= 0 {
		return fmt.Errorf("%w: SVD gradient requires positive singular values", errs.ErrInvalidState)
	}
	tolerance := 1e-12 * scale
	if dt == dtype.Float32 {
		tolerance = 1e-6 * scale
	}
	for i := 0; i < n; i++ {
		if s[i] <= tolerance {
			return fmt.Errorf("%w: SVD gradient requires positive singular values (s[%d]=%g)", errs.ErrInvalidState, i, s[i])
		}
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			diff := s[j] - s[i]
			if diff <= tolerance && diff >= -tolerance {
				return fmt.Errorf("%w: repeated singular values are not differentiable", errs.ErrInvalidState)
			}
		}
	}
	return nil
}

// svdGapQuotient menghitung (x*sj + y*si) / (sj^2 - si^2) secara stabil
// dengan menskalakan pasangan (si, sj) per maksimumnya sebelum
// mengkuadratkan: bentuk mentah overflow ke Inf (s ~1e200) atau
// underflow ke 0 (s ~1e-200) dan menghasilkan NaN/Inf untuk gradien
// yang seharusnya finite berorde 1/s.
func svdGapQuotient(x, y, si, sj float64) float64 {
	sm := si
	if sj > sm {
		sm = sj
	}
	siS, sjS := si/sm, sj/sm
	denom := (sjS - siS) * (sjS + siS)
	return (x*sjS + y*siS) / denom / sm
}

// svdCoefficient membentuk C dari GU = U^T gU, GV = V^T gV, dan gS.
func svdCoefficient(gu, gv, gs, s []float64, n int) []float64 {
	c := make([]float64, n*n)
	for i := 0; i < n; i++ {
		c[i*n+i] = gs[i]
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			a := gu[i*n+j] - gu[j*n+i]
			b := gv[i*n+j] - gv[j*n+i]
			c[i*n+j] = svdGapQuotient(a, -b, s[i], s[j])
			c[j*n+i] = svdGapQuotient(-b, a, s[i], s[j])
		}
	}
	return c
}

// svdScaleColumns membagi kolom ke-i dengan s[i].
func svdScaleColumns(mv []float64, rows, n int, s []float64) []float64 {
	out := make([]float64, len(mv))
	for i := 0; i < rows; i++ {
		for j := 0; j < n; j++ {
			out[i*n+j] = mv[i*n+j] / s[j]
		}
	}
	return out
}

func svdUBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	u, s, vt, dt, m, n, err := svdDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := svdValidateGaps(s, n, dt); err != nil {
		return nil, err
	}
	gu, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	ut := denseTranspose(u, m, n)
	guu := denseMatMul(ut, n, m, gu, n)
	zeros := make([]float64, n*n)
	c := svdCoefficient(guu, zeros, make([]float64, n), s, n)
	term := denseMatMul(denseMatMul(u, m, n, c, n), m, n, vt, n)
	projected := orthogonalProjection(u, m, n, gu)
	scaled := svdScaleColumns(projected, m, n, s)
	complement := denseMatMul(scaled, m, n, vt, n)
	for i := range term {
		term[i] += complement[i]
	}
	gradTensor, err := numberTensor(dt, term, int64(m), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func svdSBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	u, _, vt, dt, m, n, err := svdDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gs, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	scaled := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			scaled[i*n+j] = u[i*n+j] * gs[j]
		}
	}
	grad := denseMatMul(scaled, m, n, vt, n)
	gradTensor, err := numberTensor(dt, grad, int64(m), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func svdVTBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	u, s, vt, dt, m, n, err := svdDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := svdValidateGaps(s, n, dt); err != nil {
		return nil, err
	}
	gvt, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	gv := denseTranspose(gvt, n, n)
	// Konvensi antisimetrik untuk output V^T adalah Psi = dV^T V, sedangkan
	// dV = -V*Psi; tanda karena itu dinegasikan sebelum membentuk koefisien.
	gvv := denseMatMul(vt, n, n, gv, n)
	for i := range gvv {
		gvv[i] = -gvv[i]
	}
	zeros := make([]float64, n*n)
	c := svdCoefficient(zeros, gvv, make([]float64, n), s, n)
	grad := denseMatMul(denseMatMul(u, m, n, c, n), m, n, vt, n)
	gradTensor, err := numberTensor(dt, grad, int64(m), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

// svdTangent menghitung M = U^T dA V.
func svdTangent(da, u, vt []float64, m, n int) []float64 {
	ut := denseTranspose(u, m, n)
	v := denseTranspose(vt, n, n)
	return denseMatMul(denseMatMul(ut, n, m, da, n), n, n, v, n)
}

func svdUForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	u, s, vt, dt, m, n, err := svdDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := svdValidateGaps(s, n, dt); err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	mm := svdTangent(da, u, vt, m, n)
	omega := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			omega[i*n+j] = svdGapQuotient(mm[i*n+j], mm[j*n+i], s[i], s[j])
			omega[j*n+i] = -omega[i*n+j]
		}
	}
	du := denseMatMul(denseMatMul(u, m, n, omega, n), m, n, vt, n)
	projected := orthogonalProjection(u, m, n, da)
	scaled := svdScaleColumns(projected, m, n, s)
	complement := denseMatMul(scaled, m, n, vt, n)
	for i := range du {
		du[i] += complement[i]
	}
	return numberTensor(dt, du, int64(m), int64(n))
}

func svdSForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	u, _, vt, dt, m, n, err := svdDecomposition(inputs[0])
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
	mm := svdTangent(da, u, vt, m, n)
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = mm[i*n+i]
	}
	return numberTensor(dt, out, int64(n))
}

func svdVTForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	u, s, vt, dt, m, n, err := svdDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := svdValidateGaps(s, n, dt); err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(m), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	mm := svdTangent(da, u, vt, m, n)
	psi := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			value := svdGapQuotient(-mm[j*n+i], -mm[i*n+j], s[i], s[j])
			psi[i*n+j] = value
			psi[j*n+i] = -value
		}
	}
	// dV^T = Psi V^T untuk Psi = dV^T V.
	dvt := denseMatMul(psi, n, n, vt, n)
	return numberTensor(dt, dvt, int64(n), int64(n))
}
