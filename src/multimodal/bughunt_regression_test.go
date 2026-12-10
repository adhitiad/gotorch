package multimodal

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Embedding nol (dari proyeksi teks/audio mana pun) harus menjadi
// error, bukan skor matriks nol yang tampak sukses.
func TestBughuntCosineMatrixZeroEmbeddingErrors(t *testing.T) {
	if _, err := cosineMatrix([]float64{0, 0}, 1, 2, []float64{1, 0}, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("cosineMatrix vektor teks nol: err=%v, want ErrInvalidArgument", err)
	}
	if _, err := cosineMatrix([]float64{1, 0}, 1, 2, []float64{0, 0}, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("cosineMatrix vektor lawan nol: err=%v, want ErrInvalidArgument", err)
	}
	scores, err := cosineMatrix([]float64{1, 0}, 1, 2, []float64{1, 0}, 1)
	if err != nil || len(scores) != 1 || len(scores[0]) != 1 || scores[0][0] != 1 {
		t.Fatalf("cosineMatrix normal: scores=%v err=%v, want [[1]]", scores, err)
	}
}
