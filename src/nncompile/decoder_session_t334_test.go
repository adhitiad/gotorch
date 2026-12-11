package nncompile

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// mutateFloat64Parameter menulis nilai baru ke storage parameter
// (in-place, tanpa menutup handle milik parameter) persis seperti
// pembaruan bobot eager di luar sesi.
func mutateFloat64Parameter(t *testing.T, param *nn.Parameter, transform func(float64) float64) {
	t.Helper()
	current := param.Value()
	if current == nil {
		t.Fatal("parameter is closed")
	}
	values, err := tensor.Read[float64](current)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range values {
		values[i] = transform(v)
	}
	if err := tensor.Write(current, values); err != nil {
		t.Fatal(err)
	}
}

// Butir T33.4: nilai runtime tidak boleh tertangkap sebagai konstanta
// waktu kompilasi. Sesi meng-cache graph per spesialisasi; mutasi
// bobot blok (Linear attention dan norm) setelah langkah pertama
// wajib teramati langkah decode berikutnya, sama seperti eager.
func TestCompiledDecoderSessionParameterMutationObserved(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatalf("NewCompiledDecoderSession: %v", err)
	}
	defer session.Close()

	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()

	prefill := tokenStepTensor(t, []int64{2, 9}, 1, 2)
	gotPrefill := compiledStepValues(t, session, prefill)
	wantPrefill := eagerKVStep(t, model, eagerState, prefill)
	_ = prefill.Close()
	assertClose(t, "prefill before mutation", gotPrefill, wantPrefill)

	mutateFloat64Parameter(t, params["layers.0.attention.query.weight"], func(v float64) float64 { return v*1.7 + 0.31 })
	mutateFloat64Parameter(t, params["layers.1.norm2.weight"], func(v float64) float64 { return v*0.5 - 0.125 })
	mutateFloat64Parameter(t, params["embedding.weight"], func(v float64) float64 { return v + 0.05 })

	for _, tok := range []int64{5, 4} {
		step := tokenStepTensor(t, []int64{tok}, 1, 1)
		got := compiledStepValues(t, session, step)
		want := eagerKVStep(t, model, eagerState, step)
		_ = step.Close()
		assertClose(t, "decode after parameter mutation", got, want)
	}
}

// Butir T33.4: kegagalan invokasi (token di luar vocab) tidak
// mengubah state, tidak meng-cache graph parsial, dan profil sesi
// compiler mencatat kegagalan secara eksplisit (tidak ada fallback
// eager senyap di jalur sesi).
func TestCompiledDecoderSessionFailedStepCleanup(t *testing.T) {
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

	bad := tokenStepTensor(t, []int64{11}, 1, 1) // vocab=11 -> di luar rentang
	out, err := session.Step(context.Background(), bad)
	_ = bad.Close()
	if out != nil {
		_ = out.Close()
		t.Fatal("failed step must return nil output")
	}
	if !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("out-of-range step error = %v, want ErrOutOfBounds", err)
	}
	if session.Len() != 2 {
		t.Fatalf("Len after failed step = %d, want unchanged 2", session.Len())
	}

	profile := session.compilerS.Profile()
	if profile.FailedRuns != 1 {
		t.Fatalf("compiler profile FailedRuns = %d, want 1", profile.FailedRuns)
	}
	if profile.Runs != 1 {
		t.Fatalf("compiler profile Runs = %d, want 1 successful run", profile.Runs)
	}
	if profile.LastRun.PeakBytes <= 0 {
		t.Fatalf("compiler profile LastRun PeakBytes = %d, want > 0 from memory plan", profile.LastRun.PeakBytes)
	}

	// Langkah valid berikutnya pada spesialisasi yang sama berhasil
	// dan cocok dengan oracle eager tanpa percobaan gagal.
	eagerState, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		t.Fatal(err)
	}
	defer eagerState.Close()
	eagerPrefill := tokenStepTensor(t, []int64{2, 9}, 1, 2)
	_ = eagerKVStep(t, model, eagerState, eagerPrefill)
	_ = eagerPrefill.Close()
	good := tokenStepTensor(t, []int64{5}, 1, 1)
	got := compiledStepValues(t, session, good)
	want := eagerKVStep(t, model, eagerState, good)
	_ = good.Close()
	assertClose(t, "decode after failed step vs eager", got, want)
	if session.Len() != 3 {
		t.Fatalf("Len after recovery = %d, want 3", session.Len())
	}
}

// Butir T33.4: konteks yang sudah dibatalkan sebelum langkah pertama
// tidak meninggalkan entri graph parsial di cache sesi dan tidak
// mengubah state; langkah valid berikutnya berfungsi penuh.
func TestCompiledDecoderSessionCancelledFirstStepLeavesNoCacheEntry(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()
	session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatalf("NewCompiledDecoderSession: %v", err)
	}
	defer session.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	tokens := tokenStepTensor(t, []int64{1, 2}, 1, 2)
	out, err := session.Step(ctx, tokens)
	if out != nil {
		_ = out.Close()
		t.Fatal("cancelled first step must return nil output")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled first step error = %v, want context.Canceled", err)
	}
	if session.Len() != 0 {
		t.Fatalf("Len after cancelled first step = %d, want 0", session.Len())
	}
	if len(session.graphs) != 0 {
		t.Fatalf("cancelled first step cached %d graph entries, want 0", len(session.graphs))
	}

	_ = compiledStepValues(t, session, tokens)
	_ = tokens.Close()
	if session.Len() != 2 || len(session.graphs) != 1 {
		t.Fatalf("after recovery Len/graphs = %d/%d, want 2/1", session.Len(), len(session.graphs))
	}
}

// Butir T33.4: dispatch deterministik — dua sesi baru pada model yang
// sama menghasilkan logits identik persis untuk langkah yang sama,
// dan step concat pada plan decode memilih backend reference dengan
// axis sesuai kontrak.
func TestCompiledDecoderSessionDeterministicDispatch(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, false)
	defer model.Close()

	runFresh := func() (*CompiledDecoderSession, []float64) {
		session, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
		if err != nil {
			t.Fatal(err)
		}
		prefill := tokenStepTensor(t, []int64{3, 1, 8}, 1, 3)
		_ = compiledStepValues(t, session, prefill)
		_ = prefill.Close()
		decode := tokenStepTensor(t, []int64{6}, 1, 1)
		got := compiledStepValues(t, session, decode)
		_ = decode.Close()
		return session, got
	}
	sessionA, gotA := runFresh()
	defer sessionA.Close()
	sessionB, gotB := runFresh()
	defer sessionB.Close()
	if !reflect.DeepEqual(gotA, gotB) {
		t.Fatal("fresh sessions must produce bitwise identical logits for identical steps")
	}

	decodeKey := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 4, DType: dtype.Float64}.Key()
	entry, ok := sessionA.graphs[decodeKey]
	if !ok {
		t.Fatalf("decode graph entry %q missing; cached keys=%v", decodeKey, sessionA.graphs)
	}
	concatSteps := 0
	for _, step := range entry.compiled.Plan.Steps() {
		if string(step.Op) != "concat" {
			continue
		}
		concatSteps++
		if step.Backend != compute.BackendReference {
			t.Fatalf("concat step %d backend = %v, want reference", step.ID, step.Backend)
		}
		if !reflect.DeepEqual(step.Kernel.Axes, []int{2}) {
			t.Fatalf("concat step %d axes = %v, want [2]", step.ID, step.Kernel.Axes)
		}
	}
	if concatSteps == 0 {
		t.Fatal("decode graph must contain concat steps for KV materialization")
	}
}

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
