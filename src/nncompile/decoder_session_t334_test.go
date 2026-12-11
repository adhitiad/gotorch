package nncompile

import (
	"context"
	"errors"
	"reflect"
	"testing"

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

	// Langkah decode sesi default kini terbucket (ADR-0022): panjang
	// sejati 4 masuk bucket kapasitas 16.
	decodeKey := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 4, DType: dtype.Float64, KVCapacity: decoderKVBucket(4)}.Key()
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
