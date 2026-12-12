package inference

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
)

// Regresi A7: MaxSequence = maxPrompt + MaxNewTokens overflow wrap ke
// negatif untuk prompt mendekati MaxInt64, membuat semua perbandingan
// batas false dan laporan kompatibel untuk request mustahil.
func TestEvaluateBatchCompatibilityMaxSequenceOverflow(t *testing.T) {
	desc := batchDesc()
	desc.MaxPositionEmbeddings = 1024
	desc.ContextLimit = 1024
	report, err := EvaluateBatchCompatibility(desc, BatchCompatibilityInput{
		BatchSize:     1,
		MaxBatchSize:  4,
		PromptLengths: []int64{math.MaxInt64},
		MaxNewTokens:  1,
	})
	if err != nil {
		t.Fatalf("EvaluateBatchCompatibility: %v", err)
	}
	if report.MaxSequence != math.MaxInt64 {
		t.Fatalf("MaxSequence = %d, want saturated MaxInt64", report.MaxSequence)
	}
	if report.Compatible {
		t.Fatalf("report = %+v, want incompatible (sequence exceeds every limit)", report)
	}
}

// Regresi A3: jalur eager loadWeights mengembalikan cache nil pada
// error sehingga cleanup defer di Load tidak pernah Trim — entry idle
// berreservasi budget dari tensor yang sudah berhasil dimaterialisasi
// bocor permanen per kegagalan load.
func TestGGUFEagerLoadFailureReleasesCacheBudget(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	if len(art.TensorInfos) < 2 {
		t.Fatalf("fixture TensorInfos = %d, want at least 2", len(art.TensorInfos))
	}
	// Tensor terakhir sengaja dibuat gagal materialisasi (dimensi
	// tidak cocok dengan isi berkas) setelah tensor-tensor awal sukses.
	art.TensorInfos[len(art.TensorInfos)-1].Dimensions = []int64{999999}
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
		CacheBytes:         1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if err == nil {
		t.Fatal("load with doctored last tensor must fail")
	}
	usage := budget.Stats().Usage
	if usage.CacheBytes != 0 || usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget after failed eager load not clean: %+v (cache idle reservations leaked)", usage)
	}
}

// Regresi A13: Generate/GenerateBatch dengan ctx nil harus
// mengembalikan error, bukan panic nil-pointer di ctx.Err().
func TestTextGeneratorNilContextRejected(t *testing.T) {
	g := &TextGenerator{ForwardFn: fakeForward, Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42}, Limits: TextLimits{MaxBatchSize: 2, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 20}}
	if _, err := g.GenerateBatch(nil, []TextRequest{{PromptIDs: []int64{1}}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("GenerateBatch(nil ctx) err = %v, want ErrInvalidArgument", err)
	}
	if _, err := g.Generate(nil, TextRequest{PromptIDs: []int64{1}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Generate(nil ctx) err = %v, want ErrInvalidArgument", err)
	}
	if _, err := g.GenerateStream(nil, TextRequest{PromptIDs: []int64{1}}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("GenerateStream(nil ctx) err = %v, want ErrInvalidArgument", err)
	}
}
