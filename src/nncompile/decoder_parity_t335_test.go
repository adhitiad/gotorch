package nncompile

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TestDecoderIntermediateParity membandingkan tensor antara compiled
// dan eager pada setiap tahap komposisi model (embedding, output
// tiap blok, hidden final) dengan kebijakan toleransi per operasi:
// salinan persis (gather) harus identik bitwise, komposisi float64
// dalam toleransi relatif 1e-9 yang sama dengan suite T33.2.
func TestDecoderIntermediateParity(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	arch := decoderContractTestArch()
	const batch, seqLen = 2, 3
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: batch, SeqLen: seqLen, KVLength: seqLen, DType: dtype.Float64},
	}
	builder := NewBuilder("decoder-intermediates")
	inputs, err := contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatal(err)
	}
	embeddingValue := builder.Gather(inputs.Parameters["embedding.weight"], inputs.Tokens)
	if embeddingValue == nil {
		t.Fatalf("gather lowering: %v", builder.err)
	}
	embeddingOut := builder.Output(embeddingValue)
	blockOuts := make([]compiler.ValueID, 0, len(model.Blocks))
	x := embeddingValue
	for _, block := range model.Blocks {
		x = builder.CausalDecoderBlock(block, x, inputs)
		if x == nil {
			t.Fatalf("block lowering: %v", builder.err)
		}
		blockOuts = append(blockOuts, builder.Output(x).ID)
	}
	hidden := builder.Norm(model.FinalNorm, x)
	if hidden == nil {
		t.Fatalf("final norm lowering: %v", builder.err)
	}
	hiddenOut := builder.Output(hidden)
	graph, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	tokens := []int64{1, 4, 2, 7, 0, 10}
	tokenTensor := tokenStepTensor(t, tokens, batch, seqLen)
	defer tokenTensor.Close()
	cosT, sinT := decoderTestRopeSlice(t, model.Blocks[0].Attention.Rotary, 0, seqLen)
	defer cosT.Close()
	defer sinT.Close()
	paramsByID := make(map[compiler.ValueID]*nn.Parameter, len(inputs.Parameters))
	for logical, value := range inputs.Parameters {
		paramsByID[value.ID] = params[logical]
	}
	runInputs, err := SeedParameterInputs(graph, paramsByID)
	if err != nil {
		t.Fatal(err)
	}
	runInputs[inputs.Tokens.ID] = tokenTensor
	runInputs[inputs.RopeCosine.ID] = cosT
	runInputs[inputs.RopeSine.ID] = sinT
	outs, err := compiler.RunCPU(context.Background(), graph, runInputs)
	if err != nil {
		t.Fatalf("compiled intermediates run: %v", err)
	}
	defer func() {
		for _, out := range outs {
			_ = out.Close()
		}
	}()

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	tokensVar, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	readVar := func(v *autograd.Variable) []float64 {
		t.Helper()
		val, err := v.Value()
		if err != nil {
			t.Fatal(err)
		}
		defer val.Close()
		return readFloats(t, val)
	}
	embeddedVar, err := model.Embedding.Forward(ctx, tokensVar)
	if err != nil {
		t.Fatal(err)
	}
	// Gather adalah salinan baris embedding: harus persis sama.
	if got, want := readFloats(t, outs[embeddingOut.ID]), readVar(embeddedVar); !reflect.DeepEqual(got, want) {
		t.Fatalf("embedding intermediate mismatch:\n got %v\nwant %v", got, want)
	}
	current := embeddedVar
	for layer, block := range model.Blocks {
		current, err = block.Forward(ctx, current, nil)
		if err != nil {
			t.Fatal(err)
		}
		assertCloseEps(t, "block intermediate", readFloats(t, outs[blockOuts[layer]]), readVar(current), 1e-9)
	}
	hiddenVar, err := model.FinalNorm.Forward(ctx, current)
	if err != nil {
		t.Fatal(err)
	}
	assertCloseEps(t, "final hidden intermediate", readFloats(t, outs[hiddenOut.ID]), readVar(hiddenVar), 1e-9)
}

// TestCompiledDecoderSessionKVStateParity membandingkan tensor KV
// per-layer di dalam state sesi compiled terhadap KVState eager
// setelah urutan langkah yang sama — intermediate state, bukan hanya
// logits akhir.
func TestCompiledDecoderSessionKVStateParity(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()

	assertStatesEqual := func(label string) {
		t.Helper()
		if session.state.Len() != eagerState.Len() {
			t.Fatalf("%s: lengths compiled=%d eager=%d", label, session.state.Len(), eagerState.Len())
		}
		for layer := range model.Blocks {
			compiledLayer := session.state.Layer(layer)
			eagerLayer := eagerState.Layer(layer)
			if compiledLayer == nil || eagerLayer == nil {
				t.Fatalf("%s: layer %d missing", label, layer)
			}
			assertCloseEps(t, label+" key", readFloats(t, compiledLayer.Key), readFloats(t, eagerLayer.Key), 1e-9)
			assertCloseEps(t, label+" value", readFloats(t, compiledLayer.Value), readFloats(t, eagerLayer.Value), 1e-9)
		}
	}
	for _, chunk := range [][2]int64{{0, 3}, {3, 4}, {4, 6}} {
		chunkTensor := tokenStepTensor(t, tokenChunk([]int64{1, 4, 2, 7, 0, 10}, 1, 6, chunk[0], chunk[1]), 1, chunk[1]-chunk[0])
		_ = compiledStepValues(t, session, chunkTensor)
		_ = eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		assertStatesEqual("kv state after chunk")
	}
}

// TestCompiledDecoderSessionShapeCoverage menjangkau batch dan
// chunking berbeda di dalam batas dukungan yang dideklarasikan,
// termasuk urutan sepanjang max_seq_len model uji.
func TestCompiledDecoderSessionShapeCoverage(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	cases := []struct {
		name   string
		batch  int64
		total  int64
		chunks [][2]int64
	}{
		{name: "single prefill", batch: 1, total: 4, chunks: [][2]int64{{0, 4}}},
		{name: "token by token", batch: 1, total: 6, chunks: [][2]int64{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}}},
		{name: "batch three uneven chunks", batch: 3, total: 5, chunks: [][2]int64{{0, 2}, {2, 4}, {4, 5}}},
		{name: "max length two chunks", batch: 1, total: 16, chunks: [][2]int64{{0, 8}, {8, 16}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
			if err != nil {
				t.Fatal(err)
			}
			defer session.Close()
			eagerState, err := transformer.NewKVState(len(model.Blocks))
			if err != nil {
				t.Fatal(err)
			}
			defer eagerState.Close()
			tokens := make([]int64, tc.batch*tc.total)
			for i := range tokens {
				tokens[i] = int64((i*7 + 3) % 11)
			}
			for _, chunk := range tc.chunks {
				chunkTensor := tokenStepTensor(t, tokenChunk(tokens, tc.batch, tc.total, chunk[0], chunk[1]), tc.batch, chunk[1]-chunk[0])
				got := compiledStepValues(t, session, chunkTensor)
				want := eagerKVStep(t, model, eagerState, chunkTensor)
				_ = chunkTensor.Close()
				assertCloseEps(t, "session shape coverage vs eager KV", got, want, 1e-9)
			}
			if session.Len() != tc.total {
				t.Fatalf("final Len = %d, want %d", session.Len(), tc.total)
			}
		})
	}
}

// TestCompiledDecoderSessionFloat32Parity memverifikasi dtype
// float32 dalam batas dukungan dengan toleransi yang dinyatakan
// (1e-5 relatif, sama seperti suite KV eager TASK_30).
func TestCompiledDecoderSessionFloat32Parity(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float32, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()
	for _, chunk := range [][2]int64{{0, 2}, {2, 3}, {3, 4}} {
		chunkTensor := tokenStepTensor(t, tokenChunk([]int64{2, 9, 5, 1}, 1, 4, chunk[0], chunk[1]), 1, chunk[1]-chunk[0])
		got := compiledStepValues(t, session, chunkTensor)
		want := eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		assertCloseEps(t, "float32 session vs eager KV", got, want, 1e-5)
	}
}

// TestDecoderLayoutContractT335 mempin kontrak layout compiler:
// deklarasi value graph non-kontigu ditolak eksplisit, sedangkan
// input runtime berupa view strided dibaca dengan benar oleh kernel
// reference dan menghasilkan output kontigu yang sama dengan input
// kontigu ekuivalen (tanpa korupsi senyap).
func TestDecoderLayoutContractT335(t *testing.T) {
	g := compiler.NewGraph("layout-contract")
	layoutValue, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	layoutValue.Layout = tensor.LayoutStrided
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("graph validate strided layout error = %v, want ErrInvalidLayout", err)
	}

	builder := NewBuilder("layout-builder")
	inputValue := builder.Input(dtype.Float64, []int64{2, 2})
	inputValue.Layout = tensor.LayoutStrided
	builder.Output(inputValue)
	if _, err := builder.Build(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("builder build strided layout error = %v, want ErrInvalidLayout", err)
	}

	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	runWith := func(tokens *tensor.Tensor) []float64 {
		session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
		if err != nil {
			t.Fatal(err)
		}
		defer session.Close()
		return compiledStepValues(t, session, tokens)
	}
	base, err := tensor.From([]int64{0, 2, 4, 1, 3, 5}, 1, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	view, err := base.Slice(1, 0, 5, 2) // token [0,4,3], layout strided
	if err != nil {
		t.Fatal(err)
	}
	defer view.Close()
	meta, err := view.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.Layout() != tensor.LayoutStrided {
		t.Fatalf("test setup: view layout = %v, want strided", meta.Layout())
	}
	gotStrided := runWith(view)
	plain, err := tensor.From([]int64{0, 4, 3}, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()
	gotPlain := runWith(plain)
	if !reflect.DeepEqual(gotStrided, gotPlain) {
		t.Fatal("strided token view must produce identical logits to the contiguous equivalent")
	}
}
