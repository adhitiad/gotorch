package nn

import (
	"github.com/adhitiad/gotorch/src/autograd"
)

// Cholesky mengembalikan faktor lower L dengan A = L*L^T untuk A simetris
// positif definit. Untuk A tidak simetris, bungkus dengan layout yang membuat
// grafik simetris sebelum memanggil operasi ini.
func Cholesky(ctx *Context, a *autograd.Variable) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Cholesky(a)
}

// LU mengembalikan (L, U, P) dengan P*A = L*U untuk A persegi non-singular.
// P adalah leaf tanpa gradien.
func LU(ctx *Context, a *autograd.Variable) (l, u, p *autograd.Variable, err error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, nil, nil, err
	}
	return tape.LU(a)
}

// QR mengembalikan faktor QR tereduksi A = Q*R.
func QR(ctx *Context, a *autograd.Variable) (q, r *autograd.Variable, err error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, nil, err
	}
	return tape.QR(a)
}

// SVD mengembalikan (U, S, V^T) tereduksi dari A = U*diag(S)*V^T.
func SVD(ctx *Context, a *autograd.Variable) (u, s, vt *autograd.Variable, err error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, nil, nil, err
	}
	return tape.SVD(a)
}

// Eigen mengembalikan nilai eigen menaik dan vektor eigen sebagai kolom untuk
// A simetris.
func Eigen(ctx *Context, a *autograd.Variable) (values, vectors *autograd.Variable, err error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, nil, err
	}
	return tape.Eigen(a)
}

// LeastSquares mengembalikan solusi minimum-norm dari min ||A*X - B||.
func LeastSquares(ctx *Context, a, b *autograd.Variable) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.LeastSquares(a, b)
}
