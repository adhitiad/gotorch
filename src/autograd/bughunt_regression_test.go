package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func bughuntRegVar(t *testing.T, tape *Tape, values []float64, requiresGrad bool, dims ...int64) *Variable {
	t.Helper()
	in, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	v, err := tape.NewVariable(in, requiresGrad)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// checkedNumel harus menolak overflow perkalian dimensi alih-alih
// membungkus ke nilai negatif/kecil yang kemudian dipakai make().
func TestBughuntCheckedNumelOverflow(t *testing.T) {
	if _, err := checkedNumel([]int64{3037000500, 3037000500}); err == nil {
		t.Fatal("checkedNumel menerima produk yang overflow int64")
	}
	if n, err := checkedNumel([]int64{1000000, 1000000}); err != nil || n != 1000000000000 {
		t.Fatalf("checkedNumel 1e6x1e6 = %d/%v, want 1e12 tanpa error (overflow saja yang ditolak)", n, err)
	}
	if n, err := checkedNumel([]int64{0, 5}); err != nil || n != 0 {
		t.Fatalf("checkedNumel dengan dimensi nol = %d/%v, want 0", n, err)
	}
}

// SetGrad harus menolak gradien yang signature-nya (shape/dtype) tidak
// cocok dengan nilai variabel, dan tidak menelan error Close gradien lama.
func TestBughuntSetGradRejectsMismatchedSignature(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	x := bughuntRegVar(t, tape, []float64{1, 2}, true, 2, 1)

	wrongShape, err := tensor.From([]float64{1, 2, 3}, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer wrongShape.Close()
	if err := x.SetGrad(wrongShape); err == nil {
		t.Fatal("SetGrad menerima gradien wrong-shape")
	}

	wrongDtype, err := tensor.From([]float32{1, 2}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer wrongDtype.Close()
	if err := x.SetGrad(wrongDtype); err == nil {
		t.Fatal("SetGrad menerima gradien wrong-dtype")
	}

	// Signature yang benar tetap diterima.
	right, err := tensor.From([]float64{0.5, -0.5}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetGrad(right); err != nil {
		t.Fatalf("SetGrad signature benar ditolak: %v", err)
	}
}

// Hessian/HVP harus menolak wrt dari Tape lain alih-alih diam-diam
// menghitung terhadap variabel Tape ini yang kebetulan ber-id sama.
func TestBughuntHessianRejectsCrossTapeWrt(t *testing.T) {
	ctx := context.Background()
	tape1 := NewTape()
	defer tape1.Close()
	x := bughuntRegVar(t, tape1, []float64{3, 4}, true, 2)
	xx, err := tape1.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape1.Sum(xx)
	if err != nil {
		t.Fatal(err)
	}

	tape2 := NewTape()
	defer tape2.Close()
	y := bughuntRegVar(t, tape2, []float64{9, 9}, true, 2)

	if _, err := tape1.Hessian(ctx, loss, y); err == nil {
		t.Fatal("Hessian menerima wrt dari Tape lain")
	}
	vec, err := tensor.From([]float64{1, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer vec.Close()
	if _, err := tape1.HessianVectorProduct(ctx, loss, y, vec); err == nil {
		t.Fatal("HessianVectorProduct menerima wrt dari Tape lain")
	}

	// Wrt dari Tape yang sama tetap bekerja (Hessian sum(x*x) = 2I).
	h, err := tape1.Hessian(ctx, loss, x)
	if err != nil {
		t.Fatalf("Hessian tape sendiri ditolak: %v", err)
	}
	defer h.Close()
	vals, err := tensor.Read[float64](h)
	if err != nil {
		t.Fatal(err)
	}
	if len(vals) != 4 || vals[0] != 2 || vals[1] != 0 || vals[2] != 0 || vals[3] != 2 {
		t.Fatalf("Hessian tape sendiri salah: %v", vals)
	}
}

// JVP pada Where campuran dtype: tangent yang hilang untuk x/y harus
// dibuat dari dtype x/y, bukan dari cond, agar dtype hasil tetap
// mengikuti x/y dan tidak gagal signature.
func TestBughuntJVPWhereMixedDtype(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	condIn, err := tensor.From([]float32{1, 0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	cond, err := tape.NewVariable(condIn, false)
	if err != nil {
		t.Fatal(err)
	}
	x := bughuntRegVar(t, tape, []float64{100, 200}, true, 2)
	y := bughuntRegVar(t, tape, []float64{-1, -2}, true, 2)

	out, err := tape.Where(cond, x, y)
	if err != nil {
		t.Fatal(err)
	}
	tangentY, err := tensor.From([]float64{10, 20}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tangentY.Close()

	result, err := tape.JVP(context.Background(), out, map[*Variable]*tensor.Tensor{y: tangentY})
	if err != nil {
		t.Fatalf("JVP Where campuran dtype: %v", err)
	}
	defer result.Close()
	meta, err := result.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType().String() != "float64" {
		t.Fatalf("JVP Where dtype = %s, want float64", meta.DType())
	}
	vals, err := tensor.Read[float64](result)
	if err != nil {
		t.Fatal(err)
	}
	// cond=[1,0], tangent x hilang (0), tangent y=[10,20] -> [0,20].
	if len(vals) != 2 || vals[0] != 0 || vals[1] != 20 {
		t.Fatalf("JVP Where nilai salah: %v, want [0 20]", vals)
	}
}
