package nncompile

import (
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// bucketTestModel membangun model uji kecil dengan MaxSeqLen kustom untuk
// pengujian crossing bucket (fixture standar berhenti di 16).
func bucketTestModel(t *testing.T, maxSeqLen int64) (*transformer.DecoderOnlyModel, map[string]*nn.Parameter) {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	arch := decoderContractTestArch()
	arch.MaxSeqLen = maxSeqLen
	tie := true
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
		DType:           dtype.Float64,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		t.Fatalf("build bucket test model: %v", err)
	}
	byActual := make(map[string]*nn.Parameter)
	for _, named := range model.Parameters() {
		byActual[named.Name] = named.Parameter
	}
	params := make(map[string]*nn.Parameter)
	for logical, actual := range model.ParameterNameMap() {
		param, ok := byActual[actual]
		if !ok {
			t.Fatalf("parameter %q (%q) missing", logical, actual)
		}
		params[logical] = param
	}
	delete(params, "lm_head.weight")
	return model, params
}

// TestDecoderKVBucketPolicyAndValidation memin kebijakan bucket pow2 dan
// penolakan kontrak untuk spesialisasi terbucket yang tidak valid.
func TestDecoderKVBucketPolicyAndValidation(t *testing.T) {
	bucketCases := []struct{ in, want int64 }{
		{1, 16}, {15, 16}, {16, 16}, {17, 32}, {32, 32}, {33, 64}, {40, 64},
	}
	for _, tc := range bucketCases {
		if got := decoderKVBucket(tc.in); got != tc.want {
			t.Fatalf("decoderKVBucket(%d)=%d want %d", tc.in, got, tc.want)
		}
	}
	boundCases := []struct{ in, want int64 }{
		{1, 16}, {16, 16}, {17, 32}, {1000, 1024},
	}
	for _, tc := range boundCases {
		if got := decoderKVBucketBound(tc.in); got != tc.want {
			t.Fatalf("decoderKVBucketBound(%d)=%d want %d", tc.in, got, tc.want)
		}
	}

	arch := decoderContractTestArch() // MaxSeqLen 16, bound 16
	valid := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64, KVCapacity: 16}
	if err := valid.Validate(arch); err != nil {
		t.Fatalf("valid bucketed specialization rejected: %v", err)
	}
	if valid.CachedLength() != 16 || valid.GraphKeyLength() != 17 {
		t.Fatalf("CachedLength=%d GraphKeyLength=%d, want 16/17", valid.CachedLength(), valid.GraphKeyLength())
	}
	if key := valid.Key(); key != "batch=1 seq=1 kv=17 dtype=float64 mask=false cap=16" {
		t.Fatalf("Key=%q unexpected (kv component must be graph key length 17)", key)
	}
	// Panjang sejati berbeda dalam bucket yang sama berbagi identitas graph.
	other := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 9, DType: dtype.Float64, KVCapacity: 16}
	if other.Key() != valid.Key() {
		t.Fatalf("bucketed keys differ within same bucket: %q vs %q", other.Key(), valid.Key())
	}
	legacy := DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64}
	if legacy.CachedLength() != 4 || legacy.GraphKeyLength() != 5 {
		t.Fatalf("legacy CachedLength=%d GraphKeyLength=%d, want 4/5", legacy.CachedLength(), legacy.GraphKeyLength())
	}

	invalid := []DecoderSpecialization{
		{Batch: 1, SeqLen: 3, KVLength: 3, DType: dtype.Float64, KVCapacity: 16},                       // bucketed prefill
		{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64, KVCapacity: 2},                        // capacity < cached true length 4
		{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64, KVCapacity: 32},                       // capacity > bound(16)
		{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64, KVCapacity: -1},                       // negative
		{Batch: 1, SeqLen: 1, KVLength: 5, DType: dtype.Float64, KVCapacity: 16, HasPaddingMask: true}, // bucketed + padding mask
	}
	for i, spec := range invalid {
		if err := spec.Validate(arch); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("invalid[%d] err=%v, want ErrInvalidArgument", i, err)
		}
	}
}

// TestPadAndRepackBucketedKV memin pemetaan baris per-(batch,head) pada
// padding dan repack dengan nilai berbeda di setiap posisi.
func TestPadAndRepackBucketedKV(t *testing.T) {
	values := make([]float64, 2*2*3*4)
	for i := range values {
		values[i] = float64(i + 1)
	}
	src, err := tensor.From(values, 2, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	padded, err := padKVExactToCapacity(src, 8)
	if err != nil {
		t.Fatalf("padKVExactToCapacity: %v", err)
	}
	defer padded.Close()
	paddedVals, err := tensor.Read[float64](padded)
	if err != nil {
		t.Fatal(err)
	}
	// Setiap segmen (b,h): 3 posisi pertama sama dengan src, sisanya nol.
	for b := 0; b < 2; b++ {
		for h := 0; h < 2; h++ {
			seg := (b*2 + h) * 8 * 4
			for pos := 0; pos < 3*4; pos++ {
				want := values[(b*2+h)*3*4+pos]
				if paddedVals[seg+pos] != want {
					t.Fatalf("padded b=%d h=%d pos=%d = %v, want %v", b, h, pos, paddedVals[seg+pos], want)
				}
			}
			for pos := 3 * 4; pos < 8*4; pos++ {
				if paddedVals[seg+pos] != 0 {
					t.Fatalf("padded tail b=%d h=%d pos=%d = %v, want 0", b, h, pos, paddedVals[seg+pos])
				}
			}
		}
	}

	// Graph-out buatan berbentuk [2,2,10,4] (capacity 8 + seq 2): baris
	// lama di [0:3], padding nol, baris baru di [8:10] dari sumber lain.
	graphVals := make([]float64, 2*2*10*4)
	for b := 0; b < 2; b++ {
		for h := 0; h < 2; h++ {
			base := (b*2 + h) * 10 * 4
			srcBase := (b*2 + h) * 3 * 4
			copy(graphVals[base:base+3*4], values[srcBase:srcBase+3*4])
			for pos := 0; pos < 2*4; pos++ {
				graphVals[base+8*4+pos] = -float64(b*100 + h*10 + pos + 1)
			}
		}
	}
	graphOut, err := tensor.From(graphVals, 2, 2, 10, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer graphOut.Close()
	repacked, err := repackBucketedKV(graphOut, 3, 8, 5)
	if err != nil {
		t.Fatalf("repackBucketedKV: %v", err)
	}
	defer repacked.Close()
	repackedVals, err := tensor.Read[float64](repacked)
	if err != nil {
		t.Fatal(err)
	}
	if len(repackedVals) != 2*2*5*4 {
		t.Fatalf("repacked len=%d", len(repackedVals))
	}
	for b := 0; b < 2; b++ {
		for h := 0; h < 2; h++ {
			base := (b*2 + h) * 5 * 4
			srcBase := (b*2 + h) * 3 * 4
			for pos := 0; pos < 3*4; pos++ {
				if repackedVals[base+pos] != values[srcBase+pos] {
					t.Fatalf("repacked old b=%d h=%d pos=%d = %v, want %v", b, h, pos, repackedVals[base+pos], values[srcBase+pos])
				}
			}
			for pos := 0; pos < 2*4; pos++ {
				want := -float64(b*100 + h*10 + pos + 1)
				if repackedVals[base+3*4+pos] != want {
					t.Fatalf("repacked new b=%d h=%d pos=%d = %v, want %v", b, h, pos, repackedVals[base+3*4+pos], want)
				}
			}
		}
	}
}

// TestBuildBucketedAttentionMaskValues memin nilai masker lengkap untuk
// startPos=3, capacity=8, seq=2 (posisi absolut kausal + padding internal).
func TestBuildBucketedAttentionMaskValues(t *testing.T) {
	mask, err := buildBucketedAttentionMask(dtype.Float64, 1, 2, 3, 8)
	if err != nil {
		t.Fatalf("buildBucketedAttentionMask: %v", err)
	}
	defer mask.Close()
	meta, err := mask.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if dims := meta.Shape().Dims(); !reflect.DeepEqual(dims, []int64{1, 1, 2, 10}) {
		t.Fatalf("mask dims=%v, want [1 1 2 10]", dims)
	}
	values, err := tensor.Read[float64](mask)
	if err != nil {
		t.Fatal(err)
	}
	negInf := math.Inf(-1)
	// q0 (abs 3): kunci abs 0,1,2 dan kunci baru abs 3 diizinkan.
	wantRow0 := []float64{0, 0, 0, negInf, negInf, negInf, negInf, negInf, 0, negInf}
	// q1 (abs 4): kunci abs 0..4 diizinkan.
	wantRow1 := []float64{0, 0, 0, negInf, negInf, negInf, negInf, negInf, 0, 0}
	for i := range wantRow0 {
		if values[i] != wantRow0[i] {
			t.Fatalf("mask[0][%d]=%v, want %v (row=%v)", i, values[i], wantRow0[i], values[:10])
		}
		if values[10+i] != wantRow1[i] {
			t.Fatalf("mask[1][%d]=%v, want %v (row=%v)", i, values[10+i], wantRow1[i], values[10:])
		}
	}
}

// TestCompiledDecoderSessionBucketAmortizesCompile membuktikan decode
// terbucket mengkompilasi satu graph per bucket (bukan per token) dengan
// logits dalam toleransi eager dan state KV bitwise identik dengan sesi
// exact pada fixture kecil yang sama.
func TestCompiledDecoderSessionBucketAmortizesCompile(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float64, true)
	defer model.Close()
	delete(params, "lm_head.weight")

	bucketed, err := NewCompiledDecoderSession(model, params, provenDecoderKey("rev-test", "tenant-a"))
	if err != nil {
		t.Fatal(err)
	}
	defer bucketed.Close()
	exact, err := NewCompiledDecoderSessionWithOptions(model, params, provenDecoderKey("rev-test", "tenant-a"), DecoderSessionOptions{ExactShapes: true})
	if err != nil {
		t.Fatal(err)
	}
	defer exact.Close()

	const batch = 2
	steps := [][2]int64{{0, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 8}}
	tokens := []int64{1, 4, 2, 7, 0, 10, 3, 10, 5, 9, 2, 6, 1, 8, 4, 3}
	for _, step := range steps {
		chunk := tokenChunk(tokens, batch, 8, step[0], step[1])
		chunkTensor := tokenStepTensor(t, chunk, batch, step[1]-step[0])
		gotBucketed := compiledStepValues(t, bucketed, chunkTensor)
		gotExact := compiledStepValues(t, exact, chunkTensor)
		_ = chunkTensor.Close()
		assertClose(t, "bucketed vs exact logits", gotBucketed, gotExact)
		for layer := 0; layer < len(model.Blocks); layer++ {
			for _, pair := range [][2]*tensor.Tensor{
				{bucketed.state.Layer(layer).Key, exact.state.Layer(layer).Key},
				{bucketed.state.Layer(layer).Value, exact.state.Layer(layer).Value},
			} {
				vb, err := tensor.Read[float64](pair[0])
				if err != nil {
					t.Fatal(err)
				}
				ve, err := tensor.Read[float64](pair[1])
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(vb, ve) {
					t.Fatalf("step [%d,%d) layer %d KV state not bitwise equal to exact session", step[0], step[1], layer)
				}
			}
		}
	}
	if got := bucketed.compilerS.Profile().PlansCompiled; got != 2 {
		t.Fatalf("bucketed PlansCompiled=%d, want 2 (1 prefill exact + 1 bucket)", got)
	}
	if got := exact.compilerS.Profile().PlansCompiled; got != 6 {
		t.Fatalf("exact PlansCompiled=%d, want 6 (per-length compile)", got)
	}
}

// TestCompiledDecoderSessionBucketCrossing membuktikan crossing bucket
// (kapasitas 16 -> 32 pada panjang 17) mengkompilasi spesialisasi baru
// tepat sekali dan paritas terhadap eager KV tetap berlaku setelahnya.
func TestCompiledDecoderSessionBucketCrossing(t *testing.T) {
	model, params := bucketTestModel(t, 40)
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

	const batch, total = 1, 19
	tokens := make([]int64, total)
	for i := range tokens {
		tokens[i] = int64((i*3 + 1) % 11)
	}
	steps := [][2]int64{{0, 14}, {14, 15}, {15, 16}, {16, 17}, {17, 18}, {18, 19}}
	for _, step := range steps {
		chunk := tokenChunk(tokens, batch, total, step[0], step[1])
		chunkTensor := tokenStepTensor(t, chunk, batch, step[1]-step[0])
		got := compiledStepValues(t, session, chunkTensor)
		want := eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		assertClose(t, "bucket crossing vs eager", got, want)
		if session.Len() != step[1] {
			t.Fatalf("step [%d,%d): Len=%d", step[0], step[1], session.Len())
		}
	}
	// Kompilasi: prefill exact (kv=14), bucket 16 (len 15,16), bucket 32
	// (len 17,18,19) = 3 rencana.
	if got := session.compilerS.Profile().PlansCompiled; got != 3 {
		t.Fatalf("PlansCompiled=%d, want 3 (prefill + bucket16 + bucket32)", got)
	}
}

// TestCompiledDecoderSessionBucketFloat32Parity membuktikan jalur
// terbucket juga paritas pada float32 (dtype sesi lain).
func TestCompiledDecoderSessionBucketsFloat32(t *testing.T) {
	model, params := decoderLoweringTestModel(t, dtype.Float32, true)
	defer model.Close()
	delete(params, "lm_head.weight")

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

	const batch, total = 2, 6
	tokens := []int64{1, 4, 2, 7, 0, 10, 3, 10, 5, 9, 2, 6}
	for _, step := range [][2]int64{{0, 3}, {3, 4}, {4, 6}} {
		chunk := tokenChunk(tokens, batch, total, step[0], step[1])
		chunkTensor := tokenStepTensor(t, chunk, batch, step[1]-step[0])
		got := compiledStepValues(t, session, chunkTensor)
		want := eagerKVStep(t, model, eagerState, chunkTensor)
		_ = chunkTensor.Close()
		// Toleransi float32 mengikuti suite paritas f32 TASK_30/T33.5
		// (1e-5 relatif); assertClose helper dirancang untuk float64.
		if len(got) != len(want) {
			t.Fatalf("float32 bucketed len %d vs eager %d", len(got), len(want))
		}
		for i := range got {
			diff := math.Abs(got[i] - want[i])
			tol := 1e-5 + 1e-5*math.Abs(want[i])
			if diff > tol {
				t.Fatalf("bucketed float32 vs eager[%d]: got %v want %v diff=%g tol=%g", i, got[i], want[i], diff, tol)
			}
		}
	}
}

// TestBuildBucketedAttentionMaskRejectsHugeBatch adalah regresi hunt
// 2026-12-11: dimensi user-controlled raksasa harus ditolak dengan
// ErrResourceExhausted sebelum alokasi, bukan panic makeslice/OOM.
func TestBuildBucketedAttentionMaskRejectsHugeBatch(t *testing.T) {
	_, err := buildBucketedAttentionMask(dtype.Float64, 1<<40, 1, 0, 16)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("mask raksasa err=%v, want ErrResourceExhausted", err)
	}
	// Di bawah batas tetap berfungsi.
	mask, err := buildBucketedAttentionMask(dtype.Float64, 2, 3, 2, 16)
	if err != nil {
		t.Fatalf("mask normal ditolak: %v", err)
	}
	_ = mask.Close()
}
