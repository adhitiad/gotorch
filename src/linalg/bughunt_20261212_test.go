package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustF64Tensor(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestQRHugeTallMatrixDoesNotAllocateSquareQ(t *testing.T) {
	// Input hanya 200000x2 (3.2 MB float64). Implementasi lama membuat
	// Q penuh m*m = 4e10 elemen dan panic OOM sebelum error apa pun.
	m := 200000
	values := make([]float64, m*2)
	for i := range m {
		values[2*i] = float64(i%7 + 1)
		values[2*i+1] = float64(i%5 + 1)
	}
	a := mustF64Tensor(t, values, int64(m), 2)
	defer a.Close()
	q, r, err := QR(a)
	if err != nil {
		t.Fatalf("QR tall: %v", err)
	}
	defer q.Close()
	defer r.Close()
	qMeta, err := q.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if dims := qMeta.Shape().Dims(); len(dims) != 2 || dims[0] != int64(m) || dims[1] != 2 {
		t.Fatalf("Q shape = %v, want [%d 2]", dims, m)
	}
}

func TestQRLargeFiniteValuesNoNormOverflow(t *testing.T) {
	a := mustF64Tensor(t, []float64{1e200, 1, 1e200, 0, 0, 1}, 3, 2)
	defer a.Close()
	q, r, err := QR(a)
	if err != nil {
		t.Fatalf("QR large values: %v", err)
	}
	defer q.Close()
	defer r.Close()
	qv, err := tensor.Read[float64](q)
	if err != nil {
		t.Fatal(err)
	}
	rv, err := tensor.Read[float64](r)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range append(append([]float64{}, qv...), rv...) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("QR produced non-finite output value %v (Q=%v R=%v)", v, qv, rv)
		}
	}
	// Rekonstruksi Q*R harus mendekati A secara relatif terhadap skala
	// matriks. Residu eliminasi berorde eps*skala adalah wajar untuk
	// entri nol, dan pembulatan FMA (mis. ARM64) tidak menjamin
	// kanselasi eksak yang kebetulan terjadi pada AMD64, jadi memakai
	// skala per-entri akan gagal palsu pada entri nol berskala 1e200.
	wantValues := []float64{1e200, 1, 1e200, 0, 0, 1}
	scale := 0.0
	for _, want := range wantValues {
		if ax := math.Abs(want); ax > scale {
			scale = ax
		}
	}
	for row := 0; row < 3; row++ {
		for col := 0; col < 2; col++ {
			got := qv[row*2]*rv[col] + qv[row*2+1]*rv[2+col]
			want := wantValues[row*2+col]
			rel := math.Abs(got-want) / math.Max(1, scale)
			if rel > 1e-9 {
				t.Fatalf("reconstruction[%d,%d] = %v, want %v (rel %g)", row, col, got, want, rel)
			}
		}
	}
}

func TestOuterAndDiagRejectOversizedAllocations(t *testing.T) {
	av := make([]float64, 2_000_000)
	bv := make([]float64, 2_000_000)
	a := mustF64Tensor(t, av, int64(len(av)))
	defer a.Close()
	b := mustF64Tensor(t, bv, int64(len(bv)))
	defer b.Close()
	if _, err := Outer(a, b); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Outer huge error = %v, want ErrResourceExhausted", err)
	}
	if _, err := Diag(a); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Diag huge error = %v, want ErrResourceExhausted", err)
	}
}

func TestNormInfPropagatesNaN(t *testing.T) {
	x := mustF64Tensor(t, []float64{math.NaN(), 1}, 2)
	defer x.Close()
	out, err := Norm(x, NormInf)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	values, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 1 || !math.IsNaN(values[0]) {
		t.Fatalf("NormInf([NaN,1]) = %v, want [NaN]", values)
	}
}

// Regresi B7: SVD one-sided Jacobi mengkuadratkan entri mentah;
// untuk entri >= ~1e154 kuadrat overflow ke +Inf, kondisi konvergensi
// menjadi Inf <= Inf (selalu benar) dan singular value menjadi Inf.
func TestSVDHugeEntriesFiniteSingularValues(t *testing.T) {
	a := mustF64Tensor(t, []float64{1e200, 1e200, 0, 0}, 2, 2)
	defer a.Close()
	u, s, vt, err := SVD(a)
	if err != nil {
		t.Fatalf("SVD huge: %v", err)
	}
	defer u.Close()
	defer s.Close()
	defer vt.Close()
	sv, err := tensor.Read[float64](s)
	if err != nil {
		t.Fatal(err)
	}
	want0 := math.Sqrt2 * 1e200
	if math.IsInf(sv[0], 0) || math.IsNaN(sv[0]) || math.Abs(sv[0]-want0)/want0 > 1e-12 {
		t.Fatalf("SVD singular[0] = %v, want finite ~%v", sv[0], want0)
	}
	if sv[1] != 0 {
		t.Fatalf("SVD singular[1] = %v, want 0 for rank-1 matrix", sv[1])
	}
}

// Regresi B8: target konvergensi Eigen dari norma Frobenius mentah
// overflow ke +Inf untuk entri ~1.2e308, sehingga Jacobi menyatakan
// konvergen tanpa rotasi dan mengembalikan diagonal sebagai nilai.
func TestEigenHugeEntriesConverges(t *testing.T) {
	a := mustF64Tensor(t, []float64{
		0, 0, 1.2e308,
		0, 1.2e308, 0,
		1.2e308, 0, 0,
	}, 3, 3)
	defer a.Close()
	values, _, err := Eigen(a)
	if err != nil {
		t.Fatalf("Eigen huge: %v", err)
	}
	defer values.Close()
	got, err := tensor.Read[float64](values)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{-1.2e308, 1.2e308, 1.2e308}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("eigenvalues = %v, want %v", got, want)
		}
	}
}

// Regresi B6: MatMul broadcast dan LeastSquares mengalokasikan produk
// dimensi tanpa batas backing-store kanonik (amplifikasi dari input
// kecil yang sudah termaterialisasi menjadi alokasi fatal).
func TestMatMulAndLeastSquaresRejectOversizedBroadcast(t *testing.T) {
	a := mustF64Tensor(t, make([]float64, 200000), 100000, 1, 2)
	defer a.Close()
	b := mustF64Tensor(t, make([]float64, 100000), 1, 2, 50000)
	defer b.Close()
	if _, err := MatMul(a, b); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("MatMul broadcast huge err = %v, want ErrResourceExhausted", err)
	}

	m := mustF64Tensor(t, make([]float64, 100000), 1, 100000)
	defer m.Close()
	rhs := mustF64Tensor(t, make([]float64, 100000), 1, 100000)
	defer rhs.Close()
	if _, err := LeastSquares(m, rhs); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("LeastSquares huge err = %v, want ErrResourceExhausted", err)
	}
}

// Regresi B1: lantai global eps*scale pada deflasi Schur menolkan
// subdiagonal sah 2e184 (di bawah eps*1e200) dan mengembalikan
// eigenvalue diagonal yang salah.
func TestSchurBadlyScaledNoFalseDeflation(t *testing.T) {
	a := mustF64Tensor(t, []float64{1, 1e200, 2e184, 2}, 2, 2)
	defer a.Close()
	tform, _, err := Schur(a)
	if err != nil {
		t.Fatalf("Schur: %v", err)
	}
	defer tform.Close()
	diag, err := tensor.Read[complex128](tform)
	if err != nil {
		t.Fatal(err)
	}
	got := []float64{real(diag[0]), real(diag[3])}
	want := 1.4142135623730951e192
	for _, g := range got {
		gv := math.Abs(g)
		if math.Abs(gv-want)/want > 1e-9 {
			t.Fatalf("Schur badly scaled eigenvalues = %v, want approx ±%v", got, want)
		}
	}
}

// Regresi B2: Wilkinson shift mengkuadratkan entri mentah — overflow
// ke Inf menghasilkan shift −Inf dan Givens NaN; Schur gagal pada
// matriks berskala 1e200 yang eigenvalue-nya finite.
func TestSchurHugeEntriesConverges(t *testing.T) {
	a := mustF64Tensor(t, []float64{1e200, 1e200, 1e200, -1e200}, 2, 2)
	defer a.Close()
	tform, _, err := Schur(a)
	if err != nil {
		t.Fatalf("Schur huge: %v", err)
	}
	defer tform.Close()
	diag, err := tensor.Read[complex128](tform)
	if err != nil {
		t.Fatal(err)
	}
	want := math.Sqrt2 * 1e200
	got := []float64{real(diag[0]), real(diag[3])}
	for _, g := range got {
		if math.IsInf(g, 0) || math.IsNaN(g) || math.Abs(math.Abs(g)-want)/want > 1e-9 {
			t.Fatalf("Schur huge eigenvalues = %v, want approx ±%v", got, want)
		}
	}
}

// Regresi B3: toleransi global 1e-12*maxAbs pada pencarian vektor
// null lama menolak pivot sah kecil absolut (satu-satunya entri
// kolom 0) pada matriks berskala campur, mengembalikan eigenvector
// yang salah. Pengganti triangular (complexTriangularNullVector)
// menyelesaikannya tanpa lantai absolut global.
func TestEigenGeneralBadlyScaledEigenvector(t *testing.T) {
	a := mustF64Tensor(t, []float64{0, 1e200, 0, 1}, 2, 2)
	defer a.Close()
	values, vectors, err := EigenGeneral(a)
	if err != nil {
		t.Fatalf("EigenGeneral: %v", err)
	}
	defer values.Close()
	defer vectors.Close()
	vals, err := tensor.Read[complex128](values)
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := tensor.Read[complex128](vectors)
	if err != nil {
		t.Fatal(err)
	}
	// Cari kolom untuk eigenvalue 1; residual ||A v − λ v|| harus
	// kecil relatif terhadap skala matriks (1e200).
	idx := -1
	for i, lv := range vals {
		if lv == 1 {
			idx = i
		}
	}
	if idx < 0 {
		t.Fatalf("eigenvalues = %v, want one equal to 1", vals)
	}
	v0, v1 := vecs[idx], vecs[2+idx]
	r0 := 1e200*v1 - v0 // A v − λv komponen 0: (0*v0 + 1e200*v1) − 1*v0
	r1 := 0 * v1        // komponen 1: v1 − v1
	residual := math.Hypot(cmplxAbs(r0), cmplxAbs(r1))
	if residual > 1e-12 {
		t.Fatalf("eigenvector for λ=1 residual = %v (v=[%v %v]), want ~0", residual, v0, v1)
	}
	// Vektor benar ternormalisasi ≈ [1, 1e-200]: komponen kedua kecil
	// tetapi tak-nol; vektor salah [1,0] memiliki v1 == 0 persis.
	if v1 == 0 || cmplxAbs(v0)/cmplxAbs(v1) < 1e190 {
		t.Fatalf("eigenvector for λ=1 = [%v %v], want ratio |v0/v1| ≈ 1e200", v0, v1)
	}
}

func cmplxAbs(z complex128) float64 {
	return math.Hypot(real(z), imag(z))
}

// Regresi B4: toleransi singular global 1e-12*scale menolak
// diag(1e20, 1) yang eliminasinya eksak.
func TestSolveBadlyScaledDiagonal(t *testing.T) {
	a := mustF64Tensor(t, []float64{1e20, 0, 0, 1}, 2, 2)
	defer a.Close()
	b := mustF64Tensor(t, []float64{1e20, 1}, 2)
	defer b.Close()
	x, err := Solve(a, b)
	if err != nil {
		t.Fatalf("Solve diag(1e20,1): %v", err)
	}
	defer x.Close()
	got, err := tensor.Read[float64](x)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 1 || got[1] != 1 {
		t.Fatalf("Solve diag(1e20,1) x = %v, want [1 1]", got)
	}
}

func TestSolveRejectsNonFiniteInputs(t *testing.T) {
	a := mustF64Tensor(t, []float64{math.NaN(), 0, 0, 1}, 2, 2)
	defer a.Close()
	b := mustF64Tensor(t, []float64{1, 1}, 2)
	defer b.Close()
	if _, err := Solve(a, b); err == nil {
		t.Fatal("Solve with NaN matrix succeeded, want error")
	}
	a2 := mustF64Tensor(t, []float64{1, 0, 0, 1}, 2, 2)
	defer a2.Close()
	b2 := mustF64Tensor(t, []float64{math.Inf(1), 1}, 2)
	defer b2.Close()
	if _, err := Solve(a2, b2); err == nil {
		t.Fatal("Solve with Inf rhs succeeded, want error")
	}
}
