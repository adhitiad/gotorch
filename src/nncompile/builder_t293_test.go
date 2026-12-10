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

func tapeVar(t *testing.T, tape *autograd.Tape, values []float64, shape ...int64) *autograd.Variable {
	t.Helper()
	xt, err := tensor.From(values, shape...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = xt.Close() })
	v, err := tape.NewVariable(xt, false)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func eagerRunVar(t *testing.T, run func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error)) []float64 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	nctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	out, err := run(nctx, tape)
	if err != nil {
		t.Fatal(err)
	}
	val, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer val.Close()
	return readFloats(t, val)
}

func mustAttention(t *testing.T, name string, cfg transformer.AttentionConfig) *transformer.MultiHeadAttention {
	t.Helper()
	attn, err := transformer.NewMultiHeadAttention(name, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = attn.Close() })
	return attn
}

func baseAttentionConfig(causal bool) transformer.AttentionConfig {
	return transformer.AttentionConfig{
		ModelDim: 8, QueryHeads: 2, HeadDim: 4, Causal: causal,
		DType: dtype.Float64, RNG: nn.NewRNG(31),
	}
}

// T29.3: paritas LayerNorm/RMSNorm komposisional terhadap eager.
func TestT293NormParity(t *testing.T) {
	values := patternValues(24)
	shape := []int64{2, 3, 4}

	ln, err := nn.NewLayerNorm("ln", nn.LayerNormConfig{Features: 4, DType: dtype.Float64})
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	b := NewBuilder("ln")
	x := b.Input(dtype.Float64, shape)
	y := b.LayerNorm(ln, x)
	if y == nil {
		t.Fatal("LayerNorm lowering returned nil")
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
		return ln.Forward(ctx, tapeVar(t, tape, values, shape...))
	})
	assertClose(t, "compiled layernorm vs eager", got, want)

	rn, err := nn.NewRMSNorm("rn", nn.RMSNormConfig{Features: 4, DType: dtype.Float64})
	if err != nil {
		t.Fatal(err)
	}
	defer rn.Close()
	b2 := NewBuilder("rn")
	x2 := b2.Input(dtype.Float64, shape)
	y2 := b2.RMSNorm(rn, x2)
	if y2 == nil {
		t.Fatal("RMSNorm lowering returned nil")
	}
	b2.Output(y2)
	graph2, err := b2.Build()
	if err != nil {
		t.Fatal(err)
	}
	got2 := runCompiledGraph(t, graph2, map[compiler.ValueID]any{x2.ID: xt})
	want2 := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
		return rn.Forward(ctx, tapeVar(t, tape, values, shape...))
	})
	assertClose(t, "compiled rmsnorm vs eager", got2, want2)

	// Feature mismatch ditolak pada lowering.
	b3 := NewBuilder("ln-bad")
	x3 := b3.Input(dtype.Float64, []int64{2, 3, 5})
	if v := b3.LayerNorm(ln, x3); v != nil {
		t.Fatal("feature-mismatched LayerNorm accepted")
	}
	if _, err := b3.Build(); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("feature mismatch Build err=%v want ErrInvalidShape", err)
	}
}

// T29.3: paritas attention: tanpa masker, kausal, padding, dan panjang
// query/key berbeda (cross-attention shape).
func TestT293AttentionParity(t *testing.T) {
	type attentionCase struct {
		name       string
		causal     bool
		qShape     []int64
		kvShape    []int64
		padding    []int64
		sameInputs bool
	}
	cases := []attentionCase{
		{"plain", false, []int64{2, 3, 8}, []int64{2, 3, 8}, nil, true},
		{"causal", true, []int64{2, 3, 8}, []int64{2, 3, 8}, nil, true},
		{"padding", false, []int64{2, 3, 8}, []int64{2, 3, 8}, []int64{1, 1, 0, 1, 0, 0}, true},
		{"causal-and-padding", true, []int64{2, 3, 8}, []int64{2, 3, 8}, []int64{1, 0, 1, 1, 1, 0}, true},
		{"cross-lengths", false, []int64{2, 2, 8}, []int64{2, 4, 8}, nil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			attn := mustAttention(t, "attn-"+tc.name, baseAttentionConfig(tc.causal))
			qValues := patternValues(int(tc.qShape[0] * tc.qShape[1] * tc.qShape[2]))
			kvCount := int(tc.kvShape[0] * tc.kvShape[1] * tc.kvShape[2])
			kValues := patternValues(kvCount)
			vValues := kValues
			if !tc.sameInputs {
				// Nilai K/V berbeda dari Q agar proyeksi benar-benar terpakai.
				kValues = patternValues(kvCount)
				vValues = make([]float64, kvCount)
				for i := range vValues {
					vValues[i] = 0.1*float64(i) - 1.0
				}
			} else {
				kValues = qValues
				vValues = qValues
			}

			b := NewBuilder("attn-" + tc.name)
			xq := b.Input(dtype.Float64, tc.qShape)
			var xk, xv *compiler.Value
			if tc.sameInputs {
				xk, xv = xq, xq
			} else {
				xk = b.Input(dtype.Float64, tc.kvShape)
				xv = b.Input(dtype.Float64, tc.kvShape)
			}
			y := b.MultiHeadAttention(attn, xq, xk, xv, tc.padding)
			if y == nil {
				t.Fatal("MultiHeadAttention lowering returned nil")
			}
			b.Output(y)
			graph, err := b.Build()
			if err != nil {
				t.Fatal(err)
			}
			xtq, err := tensor.From(qValues, tc.qShape...)
			if err != nil {
				t.Fatal(err)
			}
			defer xtq.Close()
			inputs := map[compiler.ValueID]any{xq.ID: xtq}
			if !tc.sameInputs {
				xtk, err := tensor.From(kValues, tc.kvShape...)
				if err != nil {
					t.Fatal(err)
				}
				defer xtk.Close()
				xtv, err := tensor.From(vValues, tc.kvShape...)
				if err != nil {
					t.Fatal(err)
				}
				defer xtv.Close()
				inputs[xk.ID] = xtk
				inputs[xv.ID] = xtv
			}
			got := runCompiledGraph(t, graph, inputs)
			want := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
				qv := tapeVar(t, tape, qValues, tc.qShape...)
				var kv, vv *autograd.Variable
				if tc.sameInputs {
					kv, vv = qv, qv
				} else {
					kv = tapeVar(t, tape, kValues, tc.kvShape...)
					vv = tapeVar(t, tape, vValues, tc.kvShape...)
				}
				return attn.Forward(ctx, qv, kv, vv, tc.padding)
			})
			assertClose(t, "compiled attention "+tc.name+" vs eager", got, want)
		})
	}
}

// T29.3: GQA/MQA, RoPE, masker yang memblokir semua kunci, dan masker
// dengan panjang salah ditolak eksplisit pada lowering.
func TestT293AttentionRejects(t *testing.T) {
	buildWith := func(t *testing.T, attn *transformer.MultiHeadAttention, mask []int64) error {
		t.Helper()
		b := NewBuilder("attn-reject")
		x := b.Input(dtype.Float64, []int64{1, 2, 8})
		if v := b.MultiHeadAttention(attn, x, x, x, mask); v != nil {
			t.Fatal("unsupported attention lowering accepted")
		}
		_, err := b.Build()
		return err
	}

	gqa := mustAttention(t, "gqa", transformer.AttentionConfig{
		ModelDim: 8, QueryHeads: 4, KeyValueHeads: 2, HeadDim: 2,
		DType: dtype.Float64, RNG: nn.NewRNG(7),
	})
	if err := buildWith(t, gqa, nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GQA Build err=%v want ErrUnsupportedOperation", err)
	}

	ropeCfg := baseAttentionConfig(false)
	ropeCfg.Position = "rope"
	ropeCfg.MaxSeqLen = 8
	rope := mustAttention(t, "rope", ropeCfg)
	if err := buildWith(t, rope, nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("RoPE Build err=%v want ErrUnsupportedOperation", err)
	}

	plain := mustAttention(t, "plain-reject", baseAttentionConfig(false))
	if err := buildWith(t, plain, []int64{0, 0}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("all-padding Build err=%v want ErrInvalidArgument", err)
	}
	if err := buildWith(t, plain, []int64{1}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("bad mask length Build err=%v want ErrInvalidShape", err)
	}
}

// T29.3: paritas FeedForward (gelu_tanh) dan SwiGLU; GELU exact ditolak.
func TestT293FeedForwardParity(t *testing.T) {
	values := patternValues(48)
	shape := []int64{2, 3, 8}

	ff, err := transformer.NewFeedForward("ff", transformer.FeedForwardConfig{
		ModelDim: 8, HiddenDim: 16, Activation: transformer.FeedForwardGELUTanh,
		DType: dtype.Float64, RNG: nn.NewRNG(41),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ff.Close()
	b := NewBuilder("ff")
	x := b.Input(dtype.Float64, shape)
	y := b.FeedForward(ff, x)
	if y == nil {
		t.Fatal("FeedForward lowering returned nil")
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
		return ff.Forward(ctx, tapeVar(t, tape, values, shape...))
	})
	assertClose(t, "compiled feedforward gelu_tanh vs eager", got, want)

	// GELU exact (erf) pada feed-forward: tidak ada kernel IR.
	ffExact, err := transformer.NewFeedForward("ff-exact", transformer.FeedForwardConfig{
		ModelDim: 8, HiddenDim: 16, DType: dtype.Float64, RNG: nn.NewRNG(43),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer ffExact.Close()
	b2 := NewBuilder("ff-exact")
	x2 := b2.Input(dtype.Float64, shape)
	if v := b2.FeedForward(ffExact, x2); v != nil {
		t.Fatal("GELU exact feed-forward lowering accepted")
	}
	if _, err := b2.Build(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("GELU exact Build err=%v want ErrUnsupportedOperation", err)
	}

	swiglu, err := transformer.NewSwiGLU("swiglu", transformer.FeedForwardConfig{
		ModelDim: 8, HiddenDim: 16, DType: dtype.Float64, RNG: nn.NewRNG(47),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer swiglu.Close()
	b3 := NewBuilder("swiglu")
	x3 := b3.Input(dtype.Float64, shape)
	y3 := b3.SwiGLU(swiglu, x3)
	if y3 == nil {
		t.Fatal("SwiGLU lowering returned nil")
	}
	b3.Output(y3)
	graph3, err := b3.Build()
	if err != nil {
		t.Fatal(err)
	}
	got3 := runCompiledGraph(t, graph3, map[compiler.ValueID]any{x3.ID: xt})
	want3 := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
		return swiglu.Forward(ctx, tapeVar(t, tape, values, shape...))
	})
	assertClose(t, "compiled swiglu vs eager", got3, want3)
}

func mustEncoderBlock(t *testing.T, name string, cfg transformer.BlockConfig) *transformer.EncoderBlock {
	t.Helper()
	block, err := transformer.NewEncoderBlock(name, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = block.Close() })
	return block
}

func encoderFixtureConfig(norm, feedForward string, causal bool, seed int64) transformer.BlockConfig {
	return transformer.BlockConfig{
		Attention: transformer.AttentionConfig{
			ModelDim: 8, QueryHeads: 2, HeadDim: 4, Causal: causal,
			DType: dtype.Float64, RNG: nn.NewRNG(seed),
		},
		HiddenDim:   16,
		Norm:        norm,
		FeedForward: feedForward,
	}
}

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
