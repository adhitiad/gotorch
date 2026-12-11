package nncompile

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func assertCloseEps(t *testing.T, label string, got, want []float64, eps float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len got=%d want=%d", label, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > eps+eps*math.Abs(want[i]) {
			arg := i
			t.Fatalf("%s[%d]: got %v want %v", label, arg, got[i], want[i])
		}
	}
}

// eagerKVStep menjalankan satu langkah ForwardWithKV eager pada tape
// baru (pola transformer kv_state_test) dan mengembalikan logits.
func eagerKVStep(t *testing.T, model *transformer.DecoderOnlyModel, state *transformer.KVState, tokens *tensor.Tensor) []float64 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	vars, err := tape.NewVariable(tokens, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := model.ForwardWithKV(ctx, vars, state)
	if err != nil {
		t.Fatalf("eager ForwardWithKV: %v", err)
	}
	val, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer val.Close()
	return readFloats(t, val)
}

func tokenStepTensor(t *testing.T, tokens []int64, batch, seq int64) *tensor.Tensor {
	t.Helper()
	out, err := tensor.From(tokens, batch, seq)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// tokenChunk memotong kolom [from,to) dari token flat [batch,total].
func tokenChunk(tokens []int64, batch, total, from, to int64) []int64 {
	out := make([]int64, 0, batch*(to-from))
	for b := int64(0); b < batch; b++ {
		out = append(out, tokens[b*total+from:b*total+to]...)
	}
	return out
}

func compiledStepValues(t *testing.T, session *CompiledDecoderSession, tokens *tensor.Tensor) []float64 {
	t.Helper()
	out, err := session.Step(context.Background(), tokens)
	if err != nil {
		t.Fatalf("compiled decoder step: %v", err)
	}
	defer out.Close()
	return readFloats(t, out)
}

func provenDecoderKey(revision, tenant string) generation.PrefixCacheKey {
	return generation.PrefixCacheKey{
		ModelRevision:   revision,
		Tokenizer:       "byte-level-test",
		PositionConfig:  "rope",
		AttentionConfig: "gqa",
		Tenant:          tenant,
	}
}

func TestCompiledDecoderSessionPrefillDecodeParity(t *testing.T) {
	for _, tie := range []bool{false, true} {
		name := "untied"
		if tie {
			name = "tied"
		}
		t.Run(name, func(t *testing.T) {
			model, params := decoderLoweringTestModel(t, dtype.Float64, tie)
			defer model.Close()
			if tie {
				delete(params, "lm_head.weight")
			}
			session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
			if err != nil {
				t.Fatalf("NewCompiledDecoderSession: %v", err)
			}
			defer session.Close()

			const batch, total = 2, 5
			tokens := []int64{1, 4, 2, 7, 0, 10, 3, 10, 5, 9}
			steps := [][2]int64{{0, 3}, {3, 4}, {4, 5}}

			eagerState, err := transformer.NewKVState(len(model.Blocks))
			if err != nil {
				t.Fatal(err)
			}
			defer eagerState.Close()

			var lastCompiled []float64
			for stepIndex, step := range steps {
				chunk := tokenChunk(tokens, batch, total, step[0], step[1])
				chunkTensor := tokenStepTensor(t, chunk, batch, step[1]-step[0])
				got := compiledStepValues(t, session, chunkTensor)
				want := eagerKVStep(t, model, eagerState, chunkTensor)
				_ = chunkTensor.Close()
				assertClose(t, "compiled session vs eager KV step", got, want)
				if session.Len() != step[1] {
					t.Fatalf("step %d: session Len = %d, want %d", stepIndex, session.Len(), step[1])
				}
				lastCompiled = got
			}
			if eagerState.Len() != total {
				t.Fatalf("eager state Len = %d, want %d", eagerState.Len(), total)
			}

			// Logits langkah terakhir harus cocok dengan posisi terakhir
			// forward penuh eager atas seluruh urutan.
			fullTensor := tokenStepTensor(t, tokens, batch, total)
			defer fullTensor.Close()
			full := eagerRunVar(t, func(ctx *nn.Context, tape *autograd.Tape) (*autograd.Variable, error) {
				tokensVar, err := tape.NewVariable(fullTensor, false)
				if err != nil {
					return nil, err
				}
				return model.Forward(ctx, tokensVar, nil)
			})
			vocab := int64(11)
			wantLast := make([]float64, 0, batch*vocab)
			for b := int64(0); b < batch; b++ {
				start := (b*total + (total - 1)) * vocab
				wantLast = append(wantLast, full[start:start+vocab]...)
			}
			assertCloseEps(t, "decode last logits vs full forward", lastCompiled, wantLast, 1e-9)
		})
	}
}

func TestCompiledDecoderSessionChunkedPrefillParity(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatalf("NewCompiledDecoderSession: %v", err)
	}
	defer session.Close()

	const batch, total = 1, 5
	tokens := []int64{3, 1, 10, 4, 7}
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()
	// Chunking tidak seragam 2/2/1 membuktikan posisi absolut RoPE
	// berlanjut melintasi batas chunk prefill, bukan restart di 0.
	for _, step := range [][2]int64{{0, 2}, {2, 4}, {4, 5}} {
		chunkTensor := tokenStepTensor(t, tokenChunk(tokens, batch, total, step[0], step[1]), batch, step[1]-step[0])
		got := compiledStepValues(t, session, chunkTensor)
		want := eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		assertClose(t, "chunked compiled vs eager KV", got, want)
	}
	if session.Len() != total {
		t.Fatalf("session Len = %d, want %d", session.Len(), total)
	}
}

func TestCompiledDecoderSessionCancellationAndLimitsTransactional(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatalf("NewCompiledDecoderSession: %v", err)
	}
	defer session.Close()

	prefill := tokenStepTensor(t, []int64{2, 9}, 1, 2)
	_ = compiledStepValues(t, session, prefill)
	_ = prefill.Close()
	if session.Len() != 2 {
		t.Fatalf("Len after prefill = %d, want 2", session.Len())
	}

	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	decode := tokenStepTensor(t, []int64{5}, 1, 1)
	out, err := session.Step(cancelledCtx, decode)
	if out != nil {
		_ = out.Close()
		t.Fatal("cancelled step must return nil output")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled step error = %v, want context.Canceled", err)
	}
	if session.Len() != 2 {
		t.Fatalf("Len after cancelled step = %d, want unchanged 2", session.Len())
	}

	// Langkah yang sama setelah pembatalan berhasil dan cocok dengan
	// oracle eager yang tidak pernah melihat percobaan batal.
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()
	eagerPrefill := tokenStepTensor(t, []int64{2, 9}, 1, 2)
	_ = eagerKVStep(t, model, eagerState, eagerPrefill)
	_ = eagerPrefill.Close()
	got := compiledStepValues(t, session, decode)
	want := eagerKVStep(t, model, eagerState, decode)
	_ = decode.Close()
	assertClose(t, "post-cancel decode vs eager", got, want)

	// Langkah yang melampaui max_seq_len ditolak transaksional.
	if err := session.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if session.Len() != 0 {
		t.Fatalf("Len after Reset = %d, want 0", session.Len())
	}
	full := tokenStepTensor(t, []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5}, 1, 16)
	_ = compiledStepValues(t, session, full)
	_ = full.Close()
	extra := tokenStepTensor(t, []int64{1}, 1, 1)
	defer extra.Close()
	if _, err := session.Step(context.Background(), extra); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("over-limit step error = %v, want ErrResourceExhausted", err)
	}
	if session.Len() != 16 {
		t.Fatalf("Len after over-limit step = %d, want unchanged 16", session.Len())
	}
}

func TestCompiledDecoderSessionIsolationAndKeyValidation(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()

	if _, err := NewCompiledDecoderSession(model, params, generation.PrefixCacheKey{Tenant: "tenant-a"}); err == nil {
		t.Fatal("unproven prefix key must be rejected at session construction")
	}

	sessionA, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-a", "tenant-a"))
	if err != nil {
		t.Fatalf("session A: %v", err)
	}
	defer sessionA.Close()
	sessionB, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-b", "tenant-b"))
	if err != nil {
		t.Fatalf("session B: %v", err)
	}
	defer sessionB.Close()
	if sessionA.Key() == sessionB.Key() {
		t.Fatal("sessions with different revision/tenant keys must not share identity")
	}

	eagerA, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerA.Close()
	eagerB, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerB.Close()

	tokensA := []int64{1, 2, 3, 4}
	tokensB := []int64{10, 9, 8, 7}
	steps := [][2]int64{{0, 2}, {2, 3}, {3, 4}}
	for _, step := range steps {
		chunkA := tokenStepTensor(t, tokenChunk(tokensA, 1, 4, step[0], step[1]), 1, step[1]-step[0])
		gotA := compiledStepValues(t, sessionA, chunkA)
		wantA := eagerKVStep(t, model, eagerA, chunkA)
		_ = chunkA.Close()
		assertClose(t, "session A interleaved vs eager A", gotA, wantA)

		chunkB := tokenStepTensor(t, tokenChunk(tokensB, 1, 4, step[0], step[1]), 1, step[1]-step[0])
		gotB := compiledStepValues(t, sessionB, chunkB)
		wantB := eagerKVStep(t, model, eagerB, chunkB)
		_ = chunkB.Close()
		assertClose(t, "session B interleaved vs eager B", gotB, wantB)
	}
	if sessionA.Len() != 4 || sessionB.Len() != 4 {
		t.Fatalf("session lengths = %d/%d, want 4/4", sessionA.Len(), sessionB.Len())
	}

	// Batch asing untuk sesi yang sudah berjalan ditolak tanpa
	// mengubah state sesi.
	foreign := tokenStepTensor(t, []int64{1, 2}, 2, 1)
	defer foreign.Close()
	if _, err := sessionA.Step(context.Background(), foreign); err == nil {
		t.Fatal("step with foreign batch must be rejected")
	}
	if sessionA.Len() != 4 {
		t.Fatalf("session A Len after foreign batch = %d, want unchanged 4", sessionA.Len())
	}

	// Close idempoten; Step setelah Close gagal eksplisit.
	if err := sessionB.Close(); err != nil {
		t.Fatalf("Close B: %v", err)
	}
	if err := sessionB.Close(); err != nil {
		t.Fatalf("second Close B must be a no-op, got %v", err)
	}
	one := tokenStepTensor(t, []int64{4}, 1, 1)
	defer one.Close()
	if _, err := sessionB.Step(context.Background(), one); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("step after Close error = %v, want ErrInvalidState", err)
	}
}

func TestDecoderModelWithKVRejectsPaddingMask(t *testing.T) {
	arch := decoderContractTestArch()
	params, model := decoderContractTestParams(t, arch)
	defer model.Close()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 4, DType: dtype.Float32, HasPaddingMask: true},
	}
	builder := NewBuilder("decoder-kv-mask-reject")
	inputs, err := contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatalf("LowerInputs decode spec: %v", err)
	}
	if logits, _, _ := builder.DecoderModelWithKV(model, contract, inputs); logits != nil {
		t.Fatal("padding mask with KV lowering must be rejected")
	}
	if builder.err == nil || !strings.Contains(builder.err.Error(), "padding mask") {
		t.Fatalf("rejection err = %v, want padding mask message", builder.err)
	}
}
