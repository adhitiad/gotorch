package inference

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestGGUFLoadOOMSimulationQueueTimeoutNoLeak mensimulasikan OOM budget:
// seluruh ruang mapped ditahan pihak lain, load dengan policy queue harus
// menunggu lalu gagal saat ctx habis, tanpa menyisakan reservasi budget
// maupun handle storage.
func TestGGUFLoadOOMSimulationQueueTimeoutNoLeak(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	fileSize := info.Size()
	baseline := ModelObservability(nil).Storage

	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{HeapBytes: 1 << 30, MappedVirtualBytes: fileSize},
		Policy: memory.PressureQueue,
	})
	if err != nil {
		t.Fatal(err)
	}
	hold, err := budget.Reserve(context.Background(), memory.MemoryMappedVirtual, fileSize)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	_, err = LoadGGUFModelReadOnly(ctx, art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("load err=%v want context.DeadlineExceeded", err)
	}
	usage := budget.Stats().Usage
	if usage.MappedVirtualBytes != fileSize || usage.HeapBytes != 0 {
		t.Fatalf("usage setelah load timeout: %+v want mapped=fileSize heap=0", usage)
	}
	if budget.Stats().Waiting != 0 {
		t.Fatalf("waiting=%d want 0 (waiter queue harus bersih)", budget.Stats().Waiting)
	}
	if got := ModelObservability(nil).Storage; got != baseline {
		t.Fatalf("storage stats setelah load gagal: %+v want baseline %+v", got, baseline)
	}

	if err := hold.Release(); err != nil {
		t.Fatal(err)
	}
	// Setelah hold dilepas, load yang sama harus berhasil (tidak ada waiter
	// bocor yang menghalangi) dan Close melepaskan budget tepat sekali.
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if err != nil {
		t.Fatalf("load setelah hold dilepas: %v", err)
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	releases := budget.Stats().Releases
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close kedua: %v", err)
	}
	if got := budget.Stats().Releases; got != releases {
		t.Fatalf("releases berubah setelah Close kedua: %d -> %d", releases, got)
	}
	usage = budget.Stats().Usage
	if usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("usage setelah Close tidak bersih: %+v", usage)
	}
	if got := ModelObservability(nil).Storage; got != baseline {
		t.Fatalf("storage stats setelah Close: %+v want baseline %+v", got, baseline)
	}
}

// TestGGUFLoadFailureAfterReservationReleasesBudget memverifikasi jalur
// gagal di tengah materialisasi (shape artefak salah) melepaskan reservasi
// budget per-model dan menutup residency/file.
func TestGGUFLoadFailureAfterReservationReleasesBudget(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	for i := range art.TensorInfos {
		if art.TensorInfos[i].Name == "token_embd.weight" {
			art.TensorInfos[i].Dimensions = []int64{8} // salah: produk != jumlah nilai file
		}
	}
	baseline := ModelObservability(nil).Storage
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if err == nil {
		t.Fatal("load dengan shape salah harus gagal")
	}
	usage := budget.Stats().Usage
	if usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("usage setelah load gagal tidak bersih: %+v", usage)
	}
	if got := ModelObservability(nil).Storage; got != baseline {
		t.Fatalf("storage stats setelah load gagal: %+v want baseline %+v", got, baseline)
	}
}

// TestGGUFLoadCancelledContextNoLeak memverifikasi ctx yang sudah batal
// menggagalkan load tanpa reservasi budget dan tanpa handle storage.
func TestGGUFLoadCancelledContextNoLeak(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	baseline := ModelObservability(nil).Storage
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = LoadGGUFModelReadOnly(ctx, art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("load err=%v want context.Canceled", err)
	}
	usage := budget.Stats().Usage
	if usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("usage setelah load cancel tidak bersih: %+v", usage)
	}
	if got := ModelObservability(nil).Storage; got != baseline {
		t.Fatalf("storage stats setelah load cancel: %+v want baseline %+v", got, baseline)
	}
}

// TestModelSessionInferFailureAndCancelReleaseBudget memverifikasi reservasi
// per-request dilepas pada jalur sukses, gagal inferensi, dan ctx batal.
func TestModelSessionInferFailureAndCancelReleaseBudget(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	defer model.Close(context.Background())

	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{RequestStaging: 1024}})
	if err != nil {
		t.Fatal(err)
	}
	sess, err := NewModelSessionWithOptions(model, SessionOptions{MaxBatch: 1, Budget: budget, RequestBytes: 512})
	if err != nil {
		t.Fatalf("NewModelSessionWithOptions: %v", err)
	}
	errBoom := errors.New("infer boom")
	failErr := errBoom
	calls := 0
	if err := sess.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		calls++
		if failErr != nil {
			return nil, failErr
		}
		ids := input.([]int64)
		out, _, err := model.Forward(ctx, ids, nil)
		return out, err
	}); err != nil {
		t.Fatalf("SetInferFunc: %v", err)
	}
	if err := sess.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer sess.Close()

	// Gagal inferensi: reservasi per-request harus tetap dilepas.
	if _, err := sess.Infer(context.Background(), []int64{0, 1, 2}); !errors.Is(err, errBoom) {
		t.Fatalf("Infer err=%v want errBoom", err)
	}
	if used := budget.Stats().Usage.RequestStaging; used != 0 {
		t.Fatalf("usage setelah infer gagal=%d want 0", used)
	}

	// Ctx batal sebelum Infer: inferensi tidak jalan, tidak ada reservasi.
	failErr = nil
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := sess.Infer(cancelled, []int64{0, 1, 2}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Infer cancel err=%v want context.Canceled", err)
	}
	if calls != 1 {
		t.Fatalf("infer calls=%d want tetap 1", calls)
	}
	if used := budget.Stats().Usage.RequestStaging; used != 0 {
		t.Fatalf("usage setelah Infer cancel=%d want 0", used)
	}

	// Sukses: reservasi dilepas sesudahnya.
	out, err := sess.Infer(context.Background(), []int64{0, 1, 2})
	if err != nil {
		t.Fatalf("Infer sukses: %v", err)
	}
	if tt, ok := out.(*tensor.Tensor); ok {
		_ = tt.Close()
	}
	if used := budget.Stats().Usage.RequestStaging; used != 0 {
		t.Fatalf("usage setelah Infer sukses=%d want 0", used)
	}
}

func TestEstimateMaterializedBytesOverflow(t *testing.T) {
	_, err := estimateMaterializedBytes(
		[]TensorInfo{{Name: "x", DType: "F32", Dimensions: []int64{1 << 40, 1 << 40}}},
		dtype.Float32,
	)
	if !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("err=%v want ErrShapeOverflow", err)
	}
}

// TestGGUFGenerateCancelledContextLeavesNoBudgetResidue membuktikan
// cancellation saat generate (prefill/decode) tidak menyisakan reservasi
// budget: usage sebelum dan sesudah cancel identik (reservasi load model).
func TestGGUFGenerateCancelledContextLeavesNoBudgetResidue(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
		RequestStaging:     1024,
	}})
	if err != nil {
		t.Fatal(err)
	}
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: budget}, true)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	defer model.Close(context.Background())

	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	before := budget.Stats().Usage

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gen.GenerateIDs(ctx, []int64{0, 1}); !errors.Is(err, context.Canceled) {
		t.Fatalf("GenerateIDs cancel err=%v want context.Canceled", err)
	}
	after := budget.Stats().Usage
	if after != before {
		t.Fatalf("budget usage berubah setelah cancel: before=%+v after=%+v", before, after)
	}
}
