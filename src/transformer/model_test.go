package transformer

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
)

func boolPtr(v bool) *bool { return &v }

func decoderOnlyTestConfig(tied bool) (ArchitectureDescriptor, ModelConfig) {
	desc, _ := LookupArchitecture("decoder-only", 0)
	return desc, ModelConfig{
		VocabularySize:  11,
		HiddenDim:       8,
		Layers:          2,
		QueryHeads:      2,
		KeyValueHeads:   1, // GQA
		IntermediateDim: 16,
		MaxSeqLen:       16,
		TieWeights:      boolPtr(tied),
		DType:           dtype.Float32,
		RNG:             nn.NewRNG(7),
	}
}

func runDecoderOnly(t *testing.T, model *DecoderOnlyModel, tokenValues []int64, dims ...int64) []float64 {
	t.Helper()
	tape, ctx := newTestTape(t)
	defer tape.Close()
	tokens := newVariable(t, tape, newIntTensor(t, dims, tokenValues), false)
	output, err := model.Forward(ctx, tokens, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	return variableValues(t, output)
}

func TestDecoderOnlyModelForwardDeterministicAndCausal(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(true)
	model, err := NewDecoderOnlyModel("m", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()

	out1 := runDecoderOnly(t, model, []int64{1, 2, 3, 4}, 1, 4)
	out2 := runDecoderOnly(t, model, []int64{1, 2, 3, 4}, 1, 4)
	assertFloatClose(t, "deterministic", out1, out2, 1e-6)
	if len(out1) != 4*11 {
		t.Fatalf("logits length %d, want %d", len(out1), 4*11)
	}

	// Kausalitas: mengubah token terakhir tidak mengubah posisi awal.
	out3 := runDecoderOnly(t, model, []int64{1, 2, 3, 9}, 1, 4)
	assertFloatClose(t, "causal prefix", out3[:3*11], out1[:3*11], 1e-6)
	maxLastDiff := 0.0
	for i := 0; i < 11; i++ {
		if d := math.Abs(out3[3*11+i] - out1[3*11+i]); d > maxLastDiff {
			maxLastDiff = d
		}
	}
	if maxLastDiff < 1e-6 {
		t.Fatal("last position logits must change when last token changes")
	}
}

func TestDecoderOnlyModelTiedWeightsAndNameMap(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(true)
	model, err := NewDecoderOnlyModel("m", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	if model.Head == nil || !model.Head.Tied() {
		t.Fatal("expected tied LM head")
	}
	if model.Head.WeightParameter() != model.Embedding.Weight {
		t.Fatal("tied head must share the embedding parameter pointer")
	}
	nameMap := model.ParameterNameMap()
	for _, logical := range []string{
		"embedding.weight",
		"layers.0.attention.query.weight",
		"layers.0.attention.key.weight",
		"layers.1.attention.output.weight",
		"layers.0.norm1.weight",
		"layers.1.feed_forward.gate.weight",
		"layers.1.feed_forward.down.weight",
		"final_norm.weight",
		"lm_head.weight",
	} {
		if _, ok := nameMap[logical]; !ok {
			t.Errorf("ParameterNameMap missing %q (map=%v)", logical, nameMap)
		}
	}
	if nameMap["lm_head.weight"] != nameMap["embedding.weight"] {
		t.Fatalf("tied lm_head.weight must map to embedding actual name: %v", nameMap)
	}
	actual := map[string]bool{}
	for _, named := range model.Parameters() {
		actual[named.Name] = true
	}
	for logical, name := range nameMap {
		if !actual[name] {
			t.Errorf("logical %q maps to unknown actual %q", logical, name)
		}
	}
}

func TestDecoderOnlyModelUntiedHead(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(false)
	model, err := NewDecoderOnlyModel("m2", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	if model.Head == nil || model.Head.Tied() {
		t.Fatal("expected untied LM head")
	}
	if model.Head.WeightParameter() == model.Embedding.Weight {
		t.Fatal("untied head must not share embedding parameter")
	}
	out := runDecoderOnly(t, model, []int64{5, 6}, 1, 2)
	if len(out) != 2*11 {
		t.Fatalf("logits length %d, want %d", len(out), 2*11)
	}
}

func TestEncoderModelForward(t *testing.T) {
	desc, _ := LookupArchitecture("encoder", 0)
	cfg := ModelConfig{
		VocabularySize: 13, HiddenDim: 8, Layers: 2, QueryHeads: 2,
		IntermediateDim: 16, MaxSeqLen: 16, DType: dtype.Float32, RNG: nn.NewRNG(3),
	}
	model, err := NewEncoderModel("enc", desc, cfg)
	if err != nil {
		t.Fatalf("NewEncoderModel: %v", err)
	}
	defer model.Close()
	if model.Position == nil {
		t.Fatal("encoder descriptor uses learned positions; Position must be built")
	}
	tape, ctx := newTestTape(t)
	defer tape.Close()
	tokens := newVariable(t, tape, newIntTensor(t, []int64{2, 3}, []int64{1, 2, 3, 4, 5, 6}), false)
	output, err := model.Forward(ctx, tokens, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	assertVariableDims(t, "encoder output", output, 2, 3, 8)
	if _, ok := model.ParameterNameMap()["position.weight"]; !ok {
		t.Fatal("encoder ParameterNameMap must contain position.weight")
	}
}

func TestEncoderDecoderModelForward(t *testing.T) {
	desc, _ := LookupArchitecture("encoder-decoder", 0)
	cfg := ModelConfig{
		VocabularySize: 10, HiddenDim: 8, Layers: 1, QueryHeads: 2,
		IntermediateDim: 16, MaxSeqLen: 8, DType: dtype.Float32, RNG: nn.NewRNG(5),
	}
	model, err := NewEncoderDecoderModel("seq2seq", desc, cfg)
	if err != nil {
		t.Fatalf("NewEncoderDecoderModel: %v", err)
	}
	defer model.Close()
	tape, ctx := newTestTape(t)
	defer tape.Close()
	src := newVariable(t, tape, newIntTensor(t, []int64{1, 3}, []int64{1, 2, 3}), false)
	tgt := newVariable(t, tape, newIntTensor(t, []int64{1, 4}, []int64{4, 5, 6, 7}), false)
	output, err := model.Forward(ctx, src, tgt, nil, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	assertVariableDims(t, "seq2seq output", output, 1, 4, 10)
	nameMap := model.ParameterNameMap()
	for _, logical := range []string{
		"src_embedding.weight", "tgt_embedding.weight",
		"encoder.layers.0.attention.query.weight",
		"decoder.layers.0.cross_attention.key.weight",
		"lm_head.weight",
	} {
		if _, ok := nameMap[logical]; !ok {
			t.Errorf("ParameterNameMap missing %q", logical)
		}
	}
}

func TestAttentionRoPEIntegration(t *testing.T) {
	run := func(position string) (*autograd.Variable, *MultiHeadAttention) {
		tape, ctx := newTestTape(t)
		t.Cleanup(func() { tape.Close() })
		cfg := AttentionConfig{
			ModelDim: 8, QueryHeads: 2, KeyValueHeads: 2, HeadDim: 4,
			DType: dtype.Float32, RNG: nn.NewRNG(11),
			Position: position, MaxSeqLen: 16,
		}
		attn, err := NewMultiHeadAttention("attn", cfg)
		if err != nil {
			t.Fatalf("NewMultiHeadAttention(%q): %v", position, err)
		}
		t.Cleanup(func() { attn.Close() })
		values := make([]float64, 1*3*8)
		for i := range values {
			values[i] = float64(i%5) - 2
		}
		input := newVariable(t, tape, newFloatTensor(t, dtype.Float32, []int64{1, 3, 8}, values), false)
		output, err := attn.Forward(ctx, input, input, input, nil)
		if err != nil {
			t.Fatalf("Forward(%q): %v", position, err)
		}
		return output, attn
	}
	ropeOut, ropeAttn := run("rope")
	if ropeAttn.Rotary == nil {
		t.Fatal("rope attention must build RotaryEmbedding")
	}
	plainOut, _ := run("none")
	ropeValues := variableValues(t, ropeOut)
	plainValues := variableValues(t, plainOut)
	same := true
	for i := range ropeValues {
		if math.Abs(ropeValues[i]-plainValues[i]) > 1e-6 {
			same = false
			break
		}
	}
	if same {
		t.Fatal("RoPE must change attention output vs identical no-position attention")
	}

	// RoPE menolak headDim ganjil pada konstruksi.
	odd := AttentionConfig{
		ModelDim: 6, QueryHeads: 2, KeyValueHeads: 2, HeadDim: 3,
		DType: dtype.Float32, RNG: nn.NewRNG(1), Position: "rope", MaxSeqLen: 8,
	}
	if _, err := NewMultiHeadAttention("odd", odd); err == nil {
		t.Fatal("odd head dim with RoPE must be rejected")
	}
}
