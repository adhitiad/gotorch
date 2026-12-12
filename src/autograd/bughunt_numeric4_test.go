package autograd

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func svdBackwardFinite(t *testing.T, values []float64, dims ...int64) {
	t.Helper()
	tape := NewTape()
	defer tape.Close()
	input := factorTensor(t, values, dims...)
	defer input.Close()
	leaf, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	u, _, _, err := tape.SVD(leaf)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(u)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	grad, err := leaf.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer grad.Close()
	got, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("grad[%d] = %v non-finite (grad=%v)", i, v, got)
		}
	}
}

// Regresi A6: faktor celah SVD 1/(sj²−si²) overflow/underflow menjadi
// NaN/Inf untuk singular value skala ekstrem (2e200/1e200 dan
// 2e-200/1e-200), menginfeksi seluruh gradien U/VT.
func TestSVDBackwardExtremeScalesFinite(t *testing.T) {
	t.Run("huge", func(t *testing.T) {
		svdBackwardFinite(t, []float64{2e200, 0, 0, 1e200}, 2, 2)
	})
	t.Run("tiny", func(t *testing.T) {
		svdBackwardFinite(t, []float64{2e-200, 0, 0, 1e-200}, 2, 2)
	})
}

// Regresi A7: singular value nol lolos validasi (hanya s[0] diperiksa)
// lalu suku komplementer membagi dengan s[j]=0 menghasilkan NaN
// senyap. Kontrak SVD autograd (doc Tape.SVD) mensyaratkan semua
// singular value positif — pelanggaran harus error eksplisit.
func TestSVDZeroSingularValueBackwardRejected(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	input := factorTensor(t, []float64{2, 0, 0, 0}, 2, 2)
	defer input.Close()
	leaf, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	u, _, _, err := tape.SVD(leaf)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(u)
	if err != nil {
		t.Fatal(err)
	}
	err = tape.Backward(context.Background(), loss)
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Backward err = %v, want ErrInvalidState for zero singular value", err)
	}
}
