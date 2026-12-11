package nncompile

import (
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func decoderLoweringTestModel(t *testing.T, dt dtype.DType, tie bool) (*transformer.DecoderOnlyModel, map[string]*nn.Parameter) {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	arch := decoderContractTestArch()
	model, err := transformer.NewDecoderOnlyModel("model", desc, transformer.ModelConfig{
		VocabularySize:  arch.VocabularySize,
		HiddenDim:       arch.HiddenDim,
		Layers:          arch.Layers,
		QueryHeads:      arch.QueryHeads,
		KeyValueHeads:   arch.KVHeads,
		IntermediateDim: arch.IntermediateDim,
		MaxSeqLen:       arch.MaxSeqLen,
		RoPETheta:       arch.RoPETheta,
		TieWeights:      &tie,
		DType:           dt,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		t.Fatalf("build decoder lowering test model: %v", err)
	}
	byActual := make(map[string]*nn.Parameter)
	for _, named := range model.Parameters() {
		byActual[named.Name] = named.Parameter
	}
	params := make(map[string]*nn.Parameter)
	for logical, actual := range model.ParameterNameMap() {
		param, ok := byActual[actual]
		if !ok {
			t.Fatalf("logical parameter %q actual %q not found", logical, actual)
		}
		params[logical] = param
	}
	return model, params
}

func decoderTestRopeSlice(t *testing.T, rotary *transformer.RotaryEmbedding, start, length int64) (*tensor.Tensor, *tensor.Tensor) {
	t.Helper()
	sliceBuffer := func(buffer *nn.Buffer) *tensor.Tensor {
		values, err := tensor.Read[float64](buffer.Value())
		if err != nil {
			t.Fatal(err)
		}
		pairs := int64(len(values)) / rotary.MaxLength
		sliced := make([]float64, 0, length*pairs)
		for row := start; row < start+length; row++ {
			sliced = append(sliced, values[row*pairs:(row+1)*pairs]...)
		}
		out, err := tensor.From(sliced, length, pairs)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	return sliceBuffer(rotary.Cosine), sliceBuffer(rotary.Sine)
}

func TestDecoderRoPECompositionParity(t *testing.T) {
	values := patternValues(80)
	shape := []int64{1, 2, 5, 8}
	const seqLen, pairs = 5, 4
	cosValues := make([]float64, seqLen*pairs)
	sinValues := make([]float64, seqLen*pairs)
	for pos := 0; pos < seqLen; pos++ {
		for pair := 0; pair < pairs; pair++ {
			angle := float64(pos) * math.Pow(10000, float64(-2*pair)/8)
			cosValues[pos*pairs+pair] = math.Cos(angle)
			sinValues[pos*pairs+pair] = math.Sin(angle)
		}
	}

	b := NewBuilder("rope")
	x := b.Input(dtype.Float64, shape)
	cosV := b.Input(dtype.Float64, []int64{seqLen, pairs})
	sinV := b.Input(dtype.Float64, []int64{seqLen, pairs})
	y := b.RoPE(x, cosV, sinV)
	if y == nil {
		t.Fatalf("RoPE lowering returned nil, builder err=%v", b.err)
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
	cosT, err := tensor.From(cosValues, seqLen, pairs)
	if err != nil {
		t.Fatal(err)
	}
	defer cosT.Close()
	sinT, err := tensor.From(sinValues, seqLen, pairs)
	if err != nil {
		t.Fatal(err)
	}
	defer sinT.Close()
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt, cosV.ID: cosT, sinV.ID: sinT})
	want := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
		xv := tapeVar(t, tape, values, shape...)
		cv := tapeVar(t, tape, cosValues, seqLen, pairs)
		sv := tapeVar(t, tape, sinValues, seqLen, pairs)
		return nn.RoPE(ctx, xv, cv, sv)
	})
	assertClose(t, "compiled rope vs eager", got, want)
}

func TestDecoderAttentionGQARoPEParity(t *testing.T) {
	attn := mustAttention(t, "attn", transformer.AttentionConfig{
		ModelDim: 8, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 4,
		Causal: true, Position: "rope", RoPETheta: 10000, MaxSeqLen: 16,
		DType: dtype.Float64, RNG: nn.NewRNG(31),
	})
	values := patternValues(32)
	shape := []int64{1, 4, 8}
	cosT, sinT := decoderTestRopeSlice(t, attn.Rotary, 0, 4)
	defer cosT.Close()
	defer sinT.Close()

	b := NewBuilder("decoder-attention")
	x := b.Input(dtype.Float64, shape)
	cosV := b.Input(dtype.Float64, []int64{4, 2})
	sinV := b.Input(dtype.Float64, []int64{4, 2})
	y := b.DecoderAttention(attn, x, x, x, nil, cosV, sinV)
	if y == nil {
		t.Fatalf("DecoderAttention returned nil builder err=%v", b.err)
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
	got := runCompiledGraph(t, graph, map[compiler.ValueID]any{x.ID: xt, cosV.ID: cosT, sinV.ID: sinT})
	want := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
		xv := tapeVar(t, tape, values, shape...)
		return attn.Forward(ctx, xv, xv, xv, nil)
	})
	assertClose(t, "compiled GQA+RoPE attention vs eager", got, want)

	rejectBuilder := NewBuilder("decoder-attention-cross")
	rx := rejectBuilder.Input(dtype.Float64, shape)
	ry := rejectBuilder.Input(dtype.Float64, shape)
	rcos := rejectBuilder.Input(dtype.Float64, []int64{4, 2})
	rsin := rejectBuilder.Input(dtype.Float64, []int64{4, 2})
	if out := rejectBuilder.DecoderAttention(attn, rx, ry, ry, nil, rcos, rsin); out != nil {
		t.Fatal("cross-attention decoder lowering must be rejected in this revision")
	}
	if rejectBuilder.err == nil || !strings.Contains(rejectBuilder.err.Error(), "self-attention") {
		t.Fatalf("cross-attention rejection err = %v, want self-attention message", rejectBuilder.err)
	}
}

func TestDecoderModelLoweringParity(t *testing.T) {
	for _, tie := range []bool{false, true} {
		name := "untied"
		if tie {
			name = "tied"
		}
		t.Run(name, func(t *testing.T) {
			arch := decoderContractTestArch()
			arch.TieWeights = tie
			model, params := decoderLoweringTestModel(t, dtype.Float64, tie)
			defer model.Close()
			if tie {
				delete(params, "lm_head.weight")
			}
			contract := DecoderLoweringContract{
				Architecture:   arch,
				Specialization: DecoderSpecialization{Batch: 2, SeqLen: 3, KVLength: 3, DType: dtype.Float64},
			}
			builder := NewBuilder("decoder-model-" + name)
			inputs, err := contract.LowerInputs(builder, params)
			if err != nil {
				t.Fatalf("LowerInputs: %v", err)
			}
			out := builder.DecoderModel(model, contract, inputs)
			if out == nil {
				t.Fatalf("DecoderModel returned nil builder err=%v", builder.err)
			}
			builder.Output(out)
			graph, err := builder.Build()
			if err != nil {
				t.Fatal(err)
			}

			tokens := []int64{1, 4, 2, 7, 0, 10}
			tokenTensor, err := tensor.From(tokens, 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			defer tokenTensor.Close()
			cosT, sinT := decoderTestRopeSlice(t, model.Blocks[0].Attention.Rotary, 0, 3)
			defer cosT.Close()
			defer sinT.Close()
			paramsByValue := make(map[compiler.ValueID]*nn.Parameter, len(inputs.Parameters))
			for logical, value := range inputs.Parameters {
				paramsByValue[value.ID] = params[logical]
			}
			seeded, err := SeedParameterInputs(graph, paramsByValue)
			if err != nil {
				t.Fatal(err)
			}
			runInputs := make(map[compiler.ValueID]any, len(seeded)+3)
			for id, v := range seeded {
				runInputs[id] = v
			}
			runInputs[inputs.Tokens.ID] = tokenTensor
			runInputs[inputs.RopeCosine.ID] = cosT
			runInputs[inputs.RopeSine.ID] = sinT
			got := runCompiledGraph(t, graph, runInputs)

			want := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
				tokensVar, err := tape.NewVariable(tokenTensor, false)
				if err != nil {
					return nil, err
				}
				return model.Forward(ctx, tokensVar, nil)
			})
			assertClose(t, "compiled decoder model vs eager", got, want)
		})
	}
}

func TestDecoderModelRejectsDecodeSpecialization(t *testing.T) {
	arch := decoderContractTestArch()
	params, model := decoderContractTestParams(t, arch)
	defer model.Close()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 4, DType: dtype.Float32},
	}
	builder := NewBuilder("decoder-decode-reject")
	inputs, err := contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatalf("LowerInputs decode spec: %v", err)
	}
	if out := builder.DecoderModel(model, contract, inputs); out != nil {
		t.Fatal("decode specialization must be rejected by DecoderModel in this revision")
	}
	if builder.err == nil || !strings.Contains(builder.err.Error(), "T33.3") {
		t.Fatalf("decode rejection err = %v, want T33.3 guidance", builder.err)
	}
}
