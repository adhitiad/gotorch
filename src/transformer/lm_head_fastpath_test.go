package transformer

import (
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// lmHeadForwardValuesT48 menjalankan LMHead pada tape baru (normal
// atau borrowed) dan mengembalikan logits sebagai float64.
func lmHeadForwardValuesT48(t *testing.T, head *LMHead, dt dtype.DType, borrowed bool) []float64 {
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
	inputTensor := newFloatTensor(t, dt, []int64{1, 2, 6}, []float64{
		0.5, -1, 2, 0.25, 1.5, -0.75,
		-2, 0.5, 1, 1.25, -0.5, 3,
	})
	defer inputTensor.Close()
	input := newVariable(t, tape, inputTensor, false)
	out, err := head.Forward(ctx, input)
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
	if dims := meta.Shape().Dims(); len(dims) != 3 || dims[0] != 1 || dims[1] != 2 || dims[2] != 11 {
		t.Fatalf("shape logits %v, want [1 2 11]", dims)
	}
	switch dt {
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
		t.Fatalf("dtype %s tidak didukung uji ini", dt)
		return nil
	}
}

// TestLMHeadTiedFastPathParityT48 membuktikan jalur cepat tied
// borrowed menghasilkan logits yang sama dengan jalur tied lama
// (transpose+matmul tape) dalam toleransi resmi matmul — bit-identical
// pada backend referensi scalar, toleransi pada jalur SIMD.
func TestLMHeadTiedFastPathParityT48(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		emb, err := NewTokenEmbedding("emb", 11, 6, dt, rand.New(rand.NewSource(4)), false)
		if err != nil {
			t.Fatal(err)
		}
		values := make([]float64, 11*6)
		for i := range values {
			values[i] = float64(int64(i*17)%9)/2.0 - 2.0
		}
		setParameterValues(t, emb.Weight, values)
		head, err := NewTiedLMHead("head", emb)
		if err != nil {
			t.Fatal(err)
		}
		want := lmHeadForwardValuesT48(t, head, dt, false)
		got := lmHeadForwardValuesT48(t, head, dt, true)
		if len(got) != len(want) {
			t.Fatalf("dtype %s: panjang got %d, want %d", dt, len(got), len(want))
		}
		tol, ok := compute.DefaultTolerance(compute.OpMatMul, dt)
		if !ok {
			t.Fatal("toleransi matmul tidak ditemukan")
		}
		for i := range want {
			if !tol.Close(got[i], want[i]) {
				t.Fatalf("dtype %s index %d: got %v, want %v di luar toleransi %v", dt, i, got[i], want[i], tol)
			}
		}
		if err := head.Close(); err != nil {
			t.Fatal(err)
		}
		if err := emb.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
