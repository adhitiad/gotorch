package transformer

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// runKVStep menjalankan satu langkah ForwardWithKV pada tape baru (pola
// yang sama dengan jalur inference: tape per langkah forward).
func runKVStep(t *testing.T, model *DecoderOnlyModel, state *KVState, tokens []int64) []float64 {
	t.Helper()
	tape, ctx := newTestTape(t)
	defer tape.Close()
	dims := []int64{1, int64(len(tokens))}
	vars := newVariable(t, tape, newIntTensor(t, dims, tokens), false)
	out, err := model.ForwardWithKV(ctx, vars, state)
	if err != nil {
		t.Fatalf("ForwardWithKV %v: %v", tokens, err)
	}
	return variableValues(t, out)
}

func newKVTestModel(t *testing.T, position string) *DecoderOnlyModel {
	t.Helper()
	desc, cfg := decoderOnlyTestConfig(true)
	if position != "" {
		desc.Position = position
	}
	cfg.RNG = rand.New(rand.NewSource(7))
	model, err := NewDecoderOnlyModel("kv-test", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	t.Cleanup(func() { _ = model.Close() })
	return model
}

func TestKVForwardPrefillThenDecodeMatchesFullForward(t *testing.T) {
	model := newKVTestModel(t, "")
	tokens := []int64{1, 2, 3, 4, 5}
	full := runDecoderOnly(t, model, tokens, 1, 5)

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	defer state.Close()
	var got []float64
	got = append(got, runKVStep(t, model, state, tokens[:3])...)
	if state.Len() != 3 {
		t.Fatalf("state length after prefill = %d, want 3", state.Len())
	}
	got = append(got, runKVStep(t, model, state, tokens[3:4])...)
	got = append(got, runKVStep(t, model, state, tokens[4:])...)
	if state.Len() != 5 {
		t.Fatalf("state length after decode = %d, want 5", state.Len())
	}
	assertFloatClose(t, "prefill+decode vs full", got, full, 1e-5)
}

func TestKVForwardTokenByTokenMatchesFullForward(t *testing.T) {
	model := newKVTestModel(t, "")
	tokens := []int64{5, 4, 3, 2, 1, 0}
	full := runDecoderOnly(t, model, tokens, 1, 6)

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	defer state.Close()
	var got []float64
	for _, tok := range tokens {
		got = append(got, runKVStep(t, model, state, []int64{tok})...)
	}
	assertFloatClose(t, "token-by-token vs full", got, full, 1e-5)
}

func TestKVForwardChunkedPrefillMatchesFullForward(t *testing.T) {
	model := newKVTestModel(t, "")
	tokens := []int64{1, 0, 2, 3, 4, 5, 6}
	full := runDecoderOnly(t, model, tokens, 1, 7)

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	defer state.Close()
	var got []float64
	got = append(got, runKVStep(t, model, state, tokens[:1])...)
	got = append(got, runKVStep(t, model, state, tokens[1:4])...)
	got = append(got, runKVStep(t, model, state, tokens[4:])...)
	assertFloatClose(t, "chunked prefill vs full", got, full, 1e-5)
}

func TestKVForwardLearnedPositionMatchesFullForward(t *testing.T) {
	// Deskriptor decoder-only terpelajar khusus test (builtin decoder-only
	// memakai rope; override posisi yang bertentangan memang ditolak).
	desc := ArchitectureDescriptor{
		ID: "kv-learned-test", Version: 1, Kind: ArchitectureKindDecoderOnly,
		Norm: ComponentNormRMS, FeedForward: ComponentFFNSwiGLU,
		Position: ComponentPositionLearned, LMHead: true, TiedWeights: true,
	}
	cfg := ModelConfig{
		VocabularySize: 11, HiddenDim: 8, Layers: 2,
		QueryHeads: 2, KeyValueHeads: 1, IntermediateDim: 16,
		MaxSeqLen: 16, DType: dtype.Float32,
		RNG: nn.NewRNG(7),
	}
	model, err := NewDecoderOnlyModel("kv-learned", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel learned: %v", err)
	}
	defer model.Close()
	tokens := []int64{2, 1, 4, 3}
	full := runDecoderOnly(t, model, tokens, 1, 4)

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	defer state.Close()
	var got []float64
	got = append(got, runKVStep(t, model, state, tokens[:2])...)
	got = append(got, runKVStep(t, model, state, tokens[2:3])...)
	got = append(got, runKVStep(t, model, state, tokens[3:])...)
	assertFloatClose(t, "learned position incremental vs full", got, full, 1e-5)
}

func TestKVForwardValidationAndTransActionalState(t *testing.T) {
	model := newKVTestModel(t, "")

	if _, err := NewKVState(0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewKVState(0): got %v, want ErrInvalidArgument", err)
	}

	tape, ctx := newTestTape(t)
	defer tape.Close()
	vars := newVariable(t, tape, newIntTensor(t, []int64{1, 1}, []int64{1}), false)
	if _, err := model.ForwardWithKV(ctx, vars, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil state: got %v, want ErrInvalidArgument", err)
	}

	wrongLayers, err := NewKVState(1)
	if err != nil {
		t.Fatalf("NewKVState(1): %v", err)
	}
	defer wrongLayers.Close()
	if _, err := model.ForwardWithKV(ctx, vars, wrongLayers); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("layer mismatch: got %v, want ErrInvalidArgument", err)
	}

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	// Isi sampai batas MaxSeqLen (16).
	full16 := make([]int64, 16)
	for i := range full16 {
		full16[i] = int64(i % 11)
	}
	_ = runKVStep(t, model, state, full16)
	if state.Len() != 16 {
		t.Fatalf("state length = %d, want 16", state.Len())
	}
	if state.Layer(0) == nil || state.Layer(0).Key == nil {
		t.Fatal("cached entry layer 0 must be populated after prefill")
	}
	entryBefore := state.Layer(0).Key
	// Satu token lagi melampaui tabel RoPE: harus gagal tanpa mengubah state.
	tape2, ctx2 := newTestTape(t)
	defer tape2.Close()
	vars2 := newVariable(t, tape2, newIntTensor(t, []int64{1, 1}, []int64{1}), false)
	if _, err := model.ForwardWithKV(ctx2, vars2, state); err == nil {
		t.Fatal("step beyond MaxSeqLen must fail")
	}
	if state.Len() != 16 {
		t.Fatalf("state length changed after failed step: %d, want 16", state.Len())
	}
	if state.Layer(0).Key != entryBefore {
		t.Fatal("cached entry replaced after failed step (state must be transactional)")
	}
	if err := state.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := state.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	tape3, ctx3 := newTestTape(t)
	defer tape3.Close()
	vars3 := newVariable(t, tape3, newIntTensor(t, []int64{1, 1}, []int64{1}), false)
	if _, err := model.ForwardWithKV(ctx3, vars3, state); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("closed state: got %v, want ErrInvalidState", err)
	}
}

func TestKVStateRejectsForeignModel(t *testing.T) {
	modelA := newKVTestModel(t, "")
	// Model B: jumlah layer sama, tetapi head/dimensi berbeda.
	descB, cfgB := decoderOnlyTestConfig(true)
	cfgB.HiddenDim = 16
	cfgB.QueryHeads = 4
	cfgB.KeyValueHeads = 2
	cfgB.IntermediateDim = 32
	cfgB.RNG = nn.NewRNG(8)
	modelB, err := NewDecoderOnlyModel("kv-b", descB, cfgB)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel B: %v", err)
	}
	defer modelB.Close()

	state, err := NewKVState(2)
	if err != nil {
		t.Fatalf("NewKVState: %v", err)
	}
	defer state.Close()
	_ = runKVStep(t, modelA, state, []int64{1, 2})

	tape, ctx := newTestTape(t)
	defer tape.Close()
	vars := newVariable(t, tape, newIntTensor(t, []int64{1, 1}, []int64{3}), false)
	if _, err := modelB.ForwardWithKV(ctx, vars, state); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("foreign model state: got %v, want ErrInvalidShape", err)
	}
}
