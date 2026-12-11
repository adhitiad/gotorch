package nncompile

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// T29.3: fixture ujung-ke-ujung blok encoder terpilih — satu blok nyata
// lewat jalur penuh (attention, residual, norm, feed-forward), bukan
// graph sintetis. Ini batas klaim dukungan tahap ini.
func TestT293EncoderBlockFixture(t *testing.T) {
	shape := []int64{2, 4, 8}
	values := patternValues(64)

	runFixture := func(t *testing.T, block *transformer.EncoderBlock, padding []int64) []float64 {
		t.Helper()
		b := NewBuilder("encoder-fixture")
		x := b.Input(dtype.Float64, shape)
		y := b.EncoderBlock(block, x, padding)
		if y == nil {
			t.Fatal("EncoderBlock lowering returned nil")
		}
		b.Output(y)
		graph, err := b.Build()
		if err != nil {
			t.Fatal(err)
		}
		xt, err := tensor.From(values, shape...)
		if err != nil {
			t.Fatal(err)
		}
		defer xt.Close()
		return runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	}
	eagerBlock := func(block *transformer.EncoderBlock, padding []int64) []float64 {
		return eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
			return block.Forward(ctx, tapeVar(t, tape, values, shape...), padding)
		})
	}

	// LayerNorm + GELU-tanh, dengan padding masker.
	block1 := mustEncoderBlock(t, "enc-ln", encoderFixtureConfig(transformer.NormLayer, transformer.FeedForwardGELUTanh, false, 53))
	padding := []int64{1, 1, 1, 0, 1, 1, 0, 0}
	assertClose(t, "encoder fixture LN+GELUTanh+padding vs eager",
		runFixture(t, block1, padding), eagerBlock(block1, padding))

	// RMSNorm + SwiGLU, attention kausal end-to-end.
	block2 := mustEncoderBlock(t, "enc-rms", encoderFixtureConfig(transformer.NormRMS, transformer.FeedForwardSwiGLU, true, 59))
	assertClose(t, "encoder fixture RMS+SwiGLU+causal vs eager",
		runFixture(t, block2, nil), eagerBlock(block2, nil))

	// Feed-forward GELU exact default: blok ditolak utuh dan eksplisit.
	block3 := mustEncoderBlock(t, "enc-gelu", encoderFixtureConfig(transformer.NormLayer, transformer.FeedForwardGELU, false, 61))
	b := NewBuilder("encoder-gelu-reject")
	x := b.Input(dtype.Float64, shape)
	if v := b.EncoderBlock(block3, x, nil); v != nil {
		t.Fatal("EncoderBlock with exact GELU feed-forward lowering accepted")
	}
	if _, err := b.Build(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GELU encoder Build err=%v want ErrUnsupportedOperation", err)
	}
}

// T29.3: paritas posisi terpelajar (tabel yang diiris + add) dan
// penolakan panjang melebihi tabel.
func TestT293LearnedPositionParity(t *testing.T) {
	emb, err := transformer.NewLearnedPositionEmbedding("pos", 8, 8, dtype.Float64, nn.NewRNG(67))
	if err != nil {
		t.Fatal(err)
	}
	defer emb.Close()
	values := patternValues(48)
	shape := []int64{2, 3, 8}

	b := NewBuilder("learned-pos")
	x := b.Input(dtype.Float64, shape)
	y := b.LearnedPosition(emb, x)
	if y == nil {
		t.Fatal("LearnedPosition lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From(values, shape...)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt})
	want := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
		return emb.Forward(ctx, tapeVar(t, tape, values, shape...))
	})
	assertClose(t, "compiled learned position vs eager", got, want)

	b2 := NewBuilder("learned-pos-bad")
	x2 := b2.Input(dtype.Float64, []int64{1, 9, 8})
	if v := b2.LearnedPosition(emb, x2); v != nil {
		t.Fatal("over-length learned position accepted")
	}
	if _, err := b2.Build(); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("over-length Build err=%v want ErrInvalidShape", err)
	}
}

// T29.3: perilaku dtype — fixture blok pada float32 tetap paritas dalam
// toleransi dtype (tanpa promosi diam-diam).
func TestT293EncoderBlockFloat32(t *testing.T) {
	cfg := encoderFixtureConfig(transformer.NormLayer, transformer.FeedForwardGELUTanh, false, 71)
	cfg.Attention.DType = dtype.Float32
	block := mustEncoderBlock(t, "enc32", cfg)
	shape := []int64{1, 3, 8}
	values := patternValues(24)

	b := NewBuilder("encoder32")
	x := b.Input(dtype.Float32, shape)
	y := b.EncoderBlock(block, x, nil)
	if y == nil {
		t.Fatal("float32 EncoderBlock lowering returned nil")
	}
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	values32 := make([]float32, len(values))
	for i, v := range values {
		values32[i] = float32(v)
	}
	xt, err := tensor.From(values32, shape...)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		t.Fatal(err)
	}
	var got []float64
	for _, tv := range outs {
		got = readFloats(t, tv)
		_ = tv.Close()
	}
	want := func() []float64 {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		defer tape.Close()
		nctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		xt32, err := tensor.From(values32, shape...)
		if err != nil {
			t.Fatal(err)
		}
		defer xt32.Close()
		xv, err := tape.NewVariable(xt32, false)
		if err != nil {
			t.Fatal(err)
		}
		out, err := block.Forward(nctx, xv, nil)
		if err != nil {
			t.Fatal(err)
		}
		val, err := out.Value()
		if err != nil {
			t.Fatal(err)
		}
		defer val.Close()
		return readFloats(t, val)
	}()
	for i := range want {
		if diff := got[i] - want[i]; diff < -1e-4 || diff > 1e-4 {
			t.Fatalf("float32 encoder[%d]: got %v want %v", i, got[i], want[i])
		}
	}
}
