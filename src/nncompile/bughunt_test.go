package nncompile

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Bug hunt H1: attention causal + padding mask yang memblokir kunci
// pertama membuat baris query ke-0 fully masked (hanya kunci 0 yang
// diizinkan causal), meskipun kunci aktif ada di posisi lebih akhir.
// Lowering harus menolak eksplisit, bukan menghasilkan softmax(-Inf)
// = NaN diam-diam.
func TestBughuntCausalPaddingFullyMaskedRowRejected(t *testing.T) {
	attn := mustAttention(t, "causal-pad", baseAttentionConfig(true))
	b := NewBuilder("causal-pad")
	x := b.Input(dtype.Float64, []int64{1, 3, 8})
	// Kunci pertama ter-padding, kunci 1..2 aktif. Tanpa causal ini
	// legal; dengan causal, baris query 0 tidak punya kunci yang
	// diizinkan.
	if v := b.MultiHeadAttention(attn, x, x, x, []int64{0, 1, 1}); v != nil {
		t.Fatal("causal+padding fully-masked first row lowering accepted, want reject")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Build err=%v, want ErrInvalidArgument", err)
	}

	// Kontrol: padding di akhir (kunci terakhir) tetap legal untuk
	// semua baris causal.
	b2 := NewBuilder("causal-pad-ok")
	x2 := b2.Input(dtype.Float64, []int64{1, 3, 8})
	v2 := b2.MultiHeadAttention(attn, x2, x2, x2, []int64{1, 1, 0})
	if v2 == nil {
		t.Fatal("causal+trailing-padding lowering rejected, want accept")
	}
	b2.Output(v2)
	if _, err := b2.Build(); err != nil {
		t.Fatalf("Build valid causal+padding: %v", err)
	}
}

// Bug hunt H11: FeedForward/SwiGLU dengan dimensi output proyeksi
// terakhir != modelDim input harus ditolak pada lowering (kontrak
// eager: keluaran berbentuk sama dengan masukan), bukan reshape
// diam-diam ke bentuk output yang berbeda.
func TestBughuntFeedForwardOutputDimMismatchRejected(t *testing.T) {
	ff, err := transformer.NewFeedForward("ff-bad", transformer.FeedForwardConfig{
		ModelDim: 4, HiddenDim: 6, Activation: transformer.FeedForwardGELUTanh, DType: dtype.Float64, RNG: nn.NewRNG(3),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ff.Close()
	// Ganti proyeksi kedua dengan Linear ber-output 5 != modelDim 4.
	badSecond, err := nn.NewLinear("second-bad", nn.LinearConfig{In: 6, Out: 5, DType: dtype.Float64, RNG: nn.NewRNG(4)})
	if err != nil {
		t.Fatal(err)
	}
	defer badSecond.Close()
	ff.Second = badSecond

	b := NewBuilder("ff-bad")
	x := b.Input(dtype.Float64, []int64{1, 2, 4})
	if v := b.FeedForward(ff, x); v != nil {
		t.Fatal("feed-forward output-dim mismatch lowering accepted, want reject")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("Build err=%v, want ErrInvalidShape", err)
	}

	sg, err := transformer.NewSwiGLU("sg-bad", transformer.FeedForwardConfig{
		ModelDim: 4, HiddenDim: 6, DType: dtype.Float64, RNG: nn.NewRNG(5),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer sg.Close()
	badDown, err := nn.NewLinear("down-bad", nn.LinearConfig{In: 6, Out: 3, DType: dtype.Float64, RNG: nn.NewRNG(6)})
	if err != nil {
		t.Fatal(err)
	}
	defer badDown.Close()
	sg.Down = badDown

	b2 := NewBuilder("sg-bad")
	x2 := b2.Input(dtype.Float64, []int64{1, 2, 4})
	if v := b2.SwiGLU(sg, x2); v != nil {
		t.Fatal("swiglu output-dim mismatch lowering accepted, want reject")
	}
	if _, err := b2.Build(); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("Build err=%v, want ErrInvalidShape", err)
	}
}
