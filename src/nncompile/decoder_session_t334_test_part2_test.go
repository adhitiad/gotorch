package nncompile

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Butir T33.4: panggilan konkuren — Step pada sesi yang sama
// terserialisasi oleh mutex sesi (semua berhasil, panjang akhir
// tepat), dan sesi-sesi berbeda yang berjalan paralel menghasilkan
// hasil yang sama dengan oracle eager sekuensial masing-masing.
func TestCompiledDecoderSessionConcurrentCalls(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()

	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatalf("NewCompiledDecoderSession: %v", err)
	}
	defer session.Close()

	const workers = 8
	var wg sync.WaitGroup
	errsCh := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tokens, err := tensor.From([]int64{4}, 1, 1)
			if err != nil {
				errsCh <- err
				return
			}
			defer tokens.Close()
			out, err := session.Step(context.Background(), tokens)
			if err != nil {
				errsCh <- err
				return
			}
			defer out.Close()
			meta, err := out.Metadata()
			if err != nil {
				errsCh <- err
				return
			}
			if dims := meta.Shape().Dims(); len(dims) != 3 || dims[0] != 1 || dims[1] != 1 || dims[2] != 11 {
				t.Errorf("concurrent step logits shape = %v, want [1 1 11]", dims)
			}
			errsCh <- nil
		}()
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		if err != nil {
			t.Fatalf("concurrent same-session step: %v", err)
		}
	}
	if session.Len() != workers {
		t.Fatalf("Len after concurrent steps = %d, want %d", session.Len(), workers)
	}

	// Sesi berbeda secara paralel vs oracle eager masing-masing.
	type streamResult struct {
		final []float64
		err   error
	}
	results := make(chan streamResult, 4)
	tokenStreams := [][]int64{{1, 2, 3, 4}, {10, 9, 8, 7}, {5, 5, 5, 5}, {0, 10, 0, 10}}
	for stream := 0; stream < 4; stream++ {
		go func(tokens []int64) {
			streamSession, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
			if err != nil {
				results <- streamResult{err: err}
				return
			}
			defer streamSession.Close()
			eagerState, err := transformer.NewKVState(len(model.Blocks))
			if err != nil {
				results <- streamResult{err: err}
				return
			}
			defer eagerState.Close()
			var finalCompiled, finalEager []float64
			for _, chunk := range [][2]int64{{0, 2}, {2, 3}, {3, 4}} {
				chunkTokens := tokenChunk(tokens, 1, 4, chunk[0], chunk[1])
				chunkTensor, err := tensor.From(chunkTokens, 1, chunk[1]-chunk[0])
				if err != nil {
					results <- streamResult{err: err}
					return
				}
				out, err := streamSession.Step(context.Background(), chunkTensor)
				if err != nil {
					_ = chunkTensor.Close()
					results <- streamResult{err: err}
					return
				}
				vals, rErr := tensor.Read[float64](out)
				_ = out.Close()
				if rErr != nil {
					_ = chunkTensor.Close()
					results <- streamResult{err: rErr}
					return
				}
				tape, tErr := nn.NewTape()
				if tErr != nil {
					_ = chunkTensor.Close()
					results <- streamResult{err: tErr}
					return
				}
				ctx, cErr := nn.NewContext(tape)
				if cErr != nil {
					_ = tape.Close()
					_ = chunkTensor.Close()
					results <- streamResult{err: cErr}
					return
				}
				vars, vErr := tape.NewVariable(chunkTensor, false)
				if vErr != nil {
					_ = tape.Close()
					_ = chunkTensor.Close()
					results <- streamResult{err: vErr}
					return
				}
				eagerOut, eErr := model.ForwardWithKV(ctx, vars, eagerState)
				if eErr != nil {
					_ = tape.Close()
					_ = chunkTensor.Close()
					results <- streamResult{err: eErr}
					return
				}
				eagerVal, eErr := eagerOut.Value()
				if eErr != nil {
					_ = tape.Close()
					_ = chunkTensor.Close()
					results <- streamResult{err: eErr}
					return
				}
				eagerVals, eErr := tensor.Read[float64](eagerVal)
				_ = eagerVal.Close()
				_ = tape.Close()
				_ = chunkTensor.Close()
				if eErr != nil {
					results <- streamResult{err: eErr}
					return
				}
				finalCompiled = vals
				finalEager = eagerVals
			}
			// Tolak di dalam worker (t.Fatal tidak aman di luar
			// goroutine utama): selisih di luar toleransi assertClose
			// dilaporkan sebagai error lewat kanal.
			for i := range finalCompiled {
				diff := finalCompiled[i] - finalEager[i]
				if diff < 0 {
					diff = -diff
				}
				if diff > 1e-9+1e-9*absFloat(finalEager[i]) {
					results <- streamResult{err: errors.New("parallel session logits diverged from eager oracle")}
					return
				}
			}
			results <- streamResult{final: finalCompiled}
		}(tokenStreams[stream])
	}
	for range tokenStreams {
		res := <-results
		if res.err != nil {
			t.Fatalf("parallel session stream: %v", res.err)
		}
		if len(res.final) != 11 {
			t.Fatalf("parallel session final logits len = %d, want 11", len(res.final))
		}
	}
}

// Jalur terintegrasi pipeline opt-in: sesi dengan Optimize=true
// menghasilkan logits dan KV yang sama dengan oracle eager KV.
func TestCompiledDecoderSessionOptimizedParity(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSessionWithOptions(model, params, provenDecoderKey("rev-test", "tenant-a"), DecoderSessionOptions{Optimize: true})
	if err != nil {
		t.Fatalf("NewCompiledDecoderSessionWithOptions: %v", err)
	}
	defer session.Close()
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()
	for _, chunk := range [][2]int64{{0, 2}, {2, 3}, {3, 4}} {
		chunkTensor := tokenStepTensor(t, tokenChunk([]int64{6, 1, 9, 3}, 1, 4, chunk[0], chunk[1]), 1, chunk[1]-chunk[0])
		got := compiledStepValues(t, session, chunkTensor)
		want := eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		assertClose(t, "optimized session vs eager KV", got, want)
	}
	if session.Len() != 4 {
		t.Fatalf("optimized session Len = %d, want 4", session.Len())
	}
}

// Kepemilikan seeded: SeedParameterInputs meminjam (bukan memiliki)
// tensor parameter — handle identik dengan param.Value(), tetap
// valid setelah dipakai engine berkali-kali, dan engine tidak
// pernah menutupnya. Ini pin untuk kontrak borrowing .agent/rules/
// 02-tensor-memory.md.
func TestSeededParameterBorrowingContract(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	arch := decoderContractTestArch()
	contract := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 2, KVLength: 2, DType: dtype.Float64},
	}
	builder := NewBuilder("borrow-contract")
	inputs, err := contract.LowerInputs(builder, params)
	if err != nil {
		t.Fatal(err)
	}
	out := builder.DecoderModel(model, contract, inputs)
	if out == nil {
		t.Fatalf("DecoderModel: %v", builder.err)
	}
	builder.Output(out)
	graph, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	paramsByID := make(map[compiler.ValueID]*nn.Parameter, len(inputs.Parameters))
	for logical, value := range inputs.Parameters {
		paramsByID[value.ID] = params[logical]
	}
	seeded, err := SeedParameterInputs(graph, paramsByID)
	if err != nil {
		t.Fatal(err)
	}
	for id, param := range paramsByID {
		borrowed, ok := seeded[id].(*tensor.Tensor)
		if !ok {
			t.Fatalf("seeded value %d type %T, want *tensor.Tensor", id, seeded[id])
		}
		if borrowed != param.Value() {
			t.Fatalf("seeded value %d must be the parameter's own borrowed handle", id)
		}
		if !borrowed.Valid() {
			t.Fatalf("seeded borrowed value %d invalid before run", id)
		}
	}

	tokens := tokenStepTensor(t, []int64{3, 7}, 1, 2)
	defer tokens.Close()
	cosT, sinT := decoderTestRopeSlice(t, model.Blocks[0].Attention.Rotary, 0, 2)
	defer cosT.Close()
	defer sinT.Close()
	runInputs := make(map[compiler.ValueID]any, len(seeded)+3)
	for id, v := range seeded {
		runInputs[id] = v
	}
	runInputs[inputs.Tokens.ID] = tokens
	runInputs[inputs.RopeCosine.ID] = cosT
	runInputs[inputs.RopeSine.ID] = sinT

	var first []float64
	for run := 0; run < 2; run++ {
		outs, err := compiler.RunCPU(context.Background(), graph, runInputs)
		if err != nil {
			t.Fatalf("run %d: %v", run, err)
		}
		if len(outs) != 1 {
			t.Fatalf("run %d outputs = %d, want 1", run, len(outs))
		}
		for _, outTensor := range outs {
			values := readFloats(t, outTensor)
			_ = outTensor.Close()
			if run == 0 {
				first = values
			} else if !reflect.DeepEqual(values, first) {
				t.Fatalf("second run with same borrowed inputs diverged:\nfirst  %v\nsecond %v", first, values)
			}
		}
		for id, param := range paramsByID {
			if param.Value() != seeded[id] {
				t.Fatalf("run %d: parameter handle for value %d changed or was closed by engine", run, id)
			}
			if !param.Value().Valid() {
				t.Fatalf("run %d: borrowed parameter tensor %d invalid after engine run (borrower must not be closed by callee)", run, id)
			}
		}
	}
}

func absFloat(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
