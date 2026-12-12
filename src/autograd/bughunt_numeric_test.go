package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi numerik A1: JVP QR terhadap R membangun matriks segitiga
// yang salah (strictUpper ditranspos ke segitiga bawah), menghasilkan
// dR tak-segitiga-atas. Untuk A=I dan tangent E12, dR harus E12:
// R selalu segitiga atas karena A=[[1,eps],[0,1]] memiliki R12=eps.
func TestQRJVP_RemainsUpperTriangular(t *testing.T) {
	input := factorTensor(t, []float64{1, 0, 0, 1}, 2, 2)
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	leaf, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	_, r, err := tape.QR(leaf)
	if err != nil {
		t.Fatal(err)
	}
	seed := factorTensor(t, []float64{0, 1, 0, 0}, 2, 2)
	defer seed.Close()
	tangent, err := tape.JVP(context.Background(), r, map[*Variable]*tensor.Tensor{leaf: seed})
	if err != nil {
		t.Fatal(err)
	}
	defer tangent.Close()
	got, err := tensor.Read[float64](tangent)
	if err != nil {
		t.Fatal(err)
	}
	if got[2] != 0 {
		t.Fatalf("QR JVP dR = %v, lower entry must be 0 (R is upper triangular)", got)
	}
	// Oracle finite-difference dengan konvensi QR internal yang sama:
	// dR ≈ (R(I + eps·E12) − R(I)) / eps.
	const eps = 1e-6
	perturbed := factorTensor(t, []float64{1, eps, 0, 1}, 2, 2)
	defer perturbed.Close()
	_, r0, _, _, _, err := qrDecomposition(input)
	if err != nil {
		t.Fatal(err)
	}
	_, r1, _, _, _, err := qrDecomposition(perturbed)
	if err != nil {
		t.Fatal(err)
	}
	_ = r
	var maxErr float64
	for i := range got {
		fd := (r1[i] - r0[i]) / eps
		if diff := got[i] - fd; diff < 0 {
			if -diff > maxErr {
				maxErr = -diff
			}
		} else if diff > maxErr {
			maxErr = diff
		}
	}
	if maxErr > 1e-4 {
		t.Fatalf("QR JVP dR = %v disagrees with finite differences (max err %g)", got, maxErr)
	}
}
