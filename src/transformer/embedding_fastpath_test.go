package transformer

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"math/rand"
)

// embeddingValuesT48 menjalankan TokenEmbedding pada context biasa
// atau borrowed dan mengembalikan nilai output dalam float64.
func embeddingValuesT48(t *testing.T, emb *TokenEmbedding, indices []int64, borrowed bool) []float64 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	var ctx *nn.Context
	if borrowed {
		ctx, err = nn.NewContextWithBorrowedLeaves(tape)
	} else {
		ctx, err = nn.NewContext(tape)
	}
	if err != nil {
		t.Fatal(err)
	}
	if borrowed {
		defer ctx.ReleaseComputeRegistry()
	}
	tokensTensor, err := tensor.From(indices, 1, int64(len(indices)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokensTensor.Close()
	tokens, err := tape.NewVariable(tokensTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := emb.Forward(ctx, tokens)
	if err != nil {
		t.Fatal(err)
	}
	value, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	switch meta.DType() {
	case dtype.Float32:
		got32, err := tensor.Read[float32](value)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float64, len(got32))
		for i, v := range got32 {
			got[i] = float64(v)
		}
		return got
	case dtype.Float64:
		got, err := tensor.Read[float64](value)
		if err != nil {
			t.Fatal(err)
		}
		return got
	default:
		t.Fatalf("dtype output embedding tak terduga: %s", meta.DType())
		return nil
	}
}

// TestTokenEmbeddingFastPathParityT48 membuktikan gather jalur cepat
// borrowed bit-identical dengan jalur nn.Embedding biasa untuk
// float32/float64, dan indeks di luar rentang tetap error pada
// context borrowed (fallback ke jalur lama).
func TestTokenEmbeddingFastPathParityT48(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		emb, err := NewTokenEmbedding("emb", 11, 6, dt, rand.New(rand.NewSource(9)), false)
		if err != nil {
			t.Fatal(err)
		}
		// Isi tabel dengan pola deterministik yang sama untuk kedua jalur.
		values := make([]float64, 11*6)
		for i := range values {
			values[i] = float64(int64(i*29)%13)/2.0 - 3.0
		}
		setParameterValues(t, emb.Weight, values)

		indices := []int64{0, 3, 3, 10, 5}
		want := embeddingValuesT48(t, emb, indices, false)
		got := embeddingValuesT48(t, emb, indices, true)
		if len(got) != len(want) {
			t.Fatalf("dtype %s: panjang got %d, want %d", dt, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("dtype %s index %d: got %v, want %v persis", dt, i, got[i], want[i])
			}
		}
		if err := emb.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestTokenEmbeddingFastPathOutOfRangeT48 memastikan indeks di luar
// rentang pada context borrowed tetap menghasilkan error (jalur cepat
// menolak dan jalur lama melaporkan error kanonis).
func TestTokenEmbeddingFastPathOutOfRangeT48(t *testing.T) {
	emb, err := NewTokenEmbedding("emb", 4, 3, dtype.Float32, rand.New(rand.NewSource(2)), false)
	if err != nil {
		t.Fatal(err)
	}
	defer emb.Close()

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContextWithBorrowedLeaves(tape)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.ReleaseComputeRegistry()
	tokensTensor, err := tensor.From([]int64{0, 99}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tokensTensor.Close()
	tokens, err := tape.NewVariable(tokensTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Forward(ctx, tokens); err == nil {
		t.Fatal("embedding indeks di luar rentang pada context borrowed berhasil, want error")
	}
}
