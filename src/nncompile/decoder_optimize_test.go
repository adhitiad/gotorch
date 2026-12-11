package nncompile

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDecoderStepGraphPipelineDifferential menjalankan pipeline
// optimasi default pada clone graph langkah decode dan membuktikan
// paritas diferensial terhadap graph referensi untuk logits dan
// seluruh output KV, sekaligus mempin perilaku tiap pass pada graph
// decoder terpilih (T33.4): constant_fold tidak memiliki operasi yang
// dapat dilipat (semua operan runtime), CSE menghilangkan duplikat,
// fusion menggabungkan grup yang legal — semuanya dengan precondition
// eksplisit dari metadata pass bawaan. Memory plan kedua graph harus
// valid, berpeak positif, dan deterministik antar-kompilasi.
func TestDecoderStepGraphPipelineDifferential(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	arch := decoderContractTestArch()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 2, SeqLen: 1, KVLength: 4, DType: dtype.Float64},
	}
	builder := NewBuilder("decode-step-optimized")
	inputs, err := contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatal(err)
	}
	logits, kvKeys, kvValues := builder.DecoderModelWithKV(model, contract, inputs)
	if logits == nil {
		t.Fatalf("lowering failed: %v", builder.err)
	}
	logitsOut := builder.Output(logits)
	kvKeyOuts := make([]compiler.ValueID, 0, len(kvKeys))
	for _, k := range kvKeys {
		kvKeyOuts = append(kvKeyOuts, builder.Output(k).ID)
	}
	kvValueOuts := make([]compiler.ValueID, 0, len(kvValues))
	for _, v := range kvValues {
		kvValueOuts = append(kvValueOuts, builder.Output(v).ID)
	}
	graph, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	optimized, err := graph.Clone()
	if err != nil {
		t.Fatal(err)
	}
	diags, err := compiler.RunPipeline(optimized, &compiler.PassConfig{})
	if err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	byPass := make(map[string]compiler.PassDiagnostic, len(diags))
	for _, d := range diags {
		byPass[d.Pass] = d
		if d.Fallback {
			t.Fatalf("pass %s fell back: %s", d.Pass, d.Reason)
		}
	}
	// Pin perilaku teramati pada graph decoder tiny ini. Constant fold
	// tidak berubah: tidak ada operasi yang semua operannya konstanta
	// (masker kausal, matriks swap, dan skala selalu berpasangan
	// dengan nilai runtime; bobot kini seeded, bukan konstanta).
	if cf := byPass["constant_fold"]; cf.Changed {
		t.Fatalf("constant_fold changed decoder graph unexpectedly: %s", cf.Reason)
	}
	if cse := byPass["common_subexpression_elimination"]; !cse.Changed {
		t.Fatal("CSE must eliminate duplicate computations in the decoder step graph")
	}
	if fusion := byPass["fusion"]; !fusion.Changed {
		t.Fatal("fusion must fuse legal adjacent groups in the decoder step graph")
	}
	if optimized.Len() >= graph.Len() {
		t.Fatalf("optimized graph nodes %d !< reference %d", optimized.Len(), graph.Len())
	}

	// Memory planning deterministik dan valid untuk kedua bentuk.
	memoryOf := func(g *compiler.Graph) (peak, total int64) {
		plan, err := compiler.LowerGraph(g, compiler.NewKernelSelector(nil), 1)
		if err != nil {
			t.Fatalf("LowerGraph: %v", err)
		}
		mp, err := compiler.NewMemoryPlan(g, plan)
		if err != nil {
			t.Fatalf("NewMemoryPlan: %v", err)
		}
		return mp.PeakBytes(), mp.TotalBytes()
	}
	refPeak, _ := memoryOf(graph)
	optPeak, optTotal := memoryOf(optimized)
	optPeak2, optTotal2 := memoryOf(optimized)
	if refPeak <= 0 || optPeak <= 0 {
		t.Fatalf("memory plans must have positive peak: reference=%d optimized=%d", refPeak, optPeak)
	}
	if optPeak != optPeak2 || optTotal != optTotal2 {
		t.Fatalf("memory plan nondeterministic: (%d,%d) vs (%d,%d)", optPeak, optTotal, optPeak2, optTotal2)
	}

	// Eksekusi diferensial dengan input identik.
	paramsByValueID := make(map[compiler.ValueID]*nn.Parameter, len(inputs.Parameters))
	for logical, value := range inputs.Parameters {
		paramsByValueID[value.ID] = params[logical]
	}
	tokens, err := tensor.From([]int64{3, 7}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer tokens.Close()
	cosT, sinT := decoderTestRopeSlice(t, model.Blocks[0].Attention.Rotary, 3, 1)
	defer cosT.Close()
	defer sinT.Close()
	kvVals := make([]float64, 2*1*3*4)
	for i := range kvVals {
		kvVals[i] = float64(i)*0.05 - 1
	}
	kvTensors := make([]*tensor.Tensor, 0, 4)
	defer func() {
		for _, kv := range kvTensors {
			_ = kv.Close()
		}
	}()
	runInputs := func(g *compiler.Graph) map[compiler.ValueID]any {
		seeded, err := SeedParameterInputs(g, paramsByValueID)
		if err != nil {
			t.Fatal(err)
		}
		seeded[inputs.Tokens.ID] = tokens
		seeded[inputs.RopeCosine.ID] = cosT
		seeded[inputs.RopeSine.ID] = sinT
		for layer := range inputs.KVKeys {
			keyT, err := tensor.From(kvVals, 2, 1, 3, 4)
			if err != nil {
				t.Fatal(err)
			}
			kvTensors = append(kvTensors, keyT)
			valT, err := tensor.From(kvVals, 2, 1, 3, 4)
			if err != nil {
				t.Fatal(err)
			}
			kvTensors = append(kvTensors, valT)
			seeded[inputs.KVKeys[layer].ID] = keyT
			seeded[inputs.KVValues[layer].ID] = valT
		}
		return seeded
	}
	refOuts, err := compiler.RunCPU(context.Background(), graph, runInputs(graph))
	if err != nil {
		t.Fatalf("reference RunCPU: %v", err)
	}
	optOuts, err := compiler.RunCPU(context.Background(), optimized, runInputs(optimized))
	if err != nil {
		t.Fatalf("optimized RunCPU: %v", err)
	}
	defer func() {
		for _, out := range refOuts {
			_ = out.Close()
		}
		for _, out := range optOuts {
			_ = out.Close()
		}
	}()
	compare := func(label string, id compiler.ValueID) {
		assertClose(t, label, readFloats(t, optOuts[id]), readFloats(t, refOuts[id]))
	}
	compare("logits optimized vs reference", logitsOut.ID)
	for layer := range kvKeyOuts {
		compare("kv key optimized vs reference", kvKeyOuts[layer])
		compare("kv value optimized vs reference", kvValueOuts[layer])
	}
}
