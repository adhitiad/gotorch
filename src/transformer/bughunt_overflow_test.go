package transformer

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt: NewRotaryEmbedding mengalokasikan maxLength*pairs sebelum
// validasi overflow; produk yang overflow harus error, bukan panic.
func TestBughuntNewRotaryEmbeddingOverflow(t *testing.T) {
	if _, err := NewRotaryEmbedding("r", 3037000500, 6074001000, dtype.Float64, 10000); err == nil {
		t.Fatal("overflowing rotary table accepted, want error")
	}
}

// Bug hunt: MeanPoolTime pada input [3037000500,1,0] tidak boleh panic
// pada batch*length*batch yang overflow.
func TestBughuntMeanPoolTimeOverflow(t *testing.T) {
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	tn, err := tensor.NewTensor(dtype.Float64, 3037000500, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tn.Close() })
	v, err := tape.NewVariable(tn, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := MeanPoolTime(ctx, v); err == nil {
		t.Fatal("overflowing mean pool accepted, want error")
	}
}
