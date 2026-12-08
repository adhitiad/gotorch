package inference

import (
	"context"
	"errors"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGGUFLoadBudgetAdmissionAndRelease(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}

	// Anggaran heap terlalu kecil: load harus ditolak sebelum materialisasi,
	// dan reservasi mapped yang sempat diambil harus dilepas kembali.
	tight, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          8,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: tight}, true)
	if err == nil {
		t.Fatal("load dengan budget heap kecil harus gagal")
	}
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("load error=%v want ErrMemoryLimit", err)
	}
	usage := tight.Stats().Usage
	if usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget setelah load gagal tidak bersih: %+v", usage)
	}

	// Anggaran cukup: mapped = ukuran file, heap = estimasi materialisasi,
	// keduanya dilepas saat model ditutup.
	ample, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: ample}, true)
	if err != nil {
		t.Fatalf("load dengan budget cukup: %v", err)
	}
	usage = ample.Stats().Usage
	if usage.MappedVirtualBytes != info.Size() {
		t.Fatalf("mapped usage=%d want ukuran file %d", usage.MappedVirtualBytes, info.Size())
	}
	if usage.HeapBytes <= 0 {
		t.Fatalf("heap usage=%d want > 0", usage.HeapBytes)
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	usage = ample.Stats().Usage
	if usage.HeapBytes != 0 || usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget setelah Close tidak bersih: %+v", usage)
	}
}

func TestModelSessionPerRequestBudget(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	defer model.Close(context.Background())

	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		RequestStaging: 600,
	}})
	if err != nil {
		t.Fatal(err)
	}
	sess, err := NewModelSessionWithOptions(model, SessionOptions{MaxBatch: 1, Budget: budget, RequestBytes: 512})
	if err != nil {
		t.Fatalf("NewModelSessionWithOptions: %v", err)
	}
	calls := 0
	if err := sess.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		calls++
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

	// Pembuatan sesi tidak mereservasi apa pun; reservasi terjadi per Infer.
	if used := budget.Stats().Usage.RequestStaging; used != 0 {
		t.Fatalf("usage setelah pembuatan sesi=%d want 0", used)
	}

	runInfer := func() error {
		out, err := sess.Infer(context.Background(), []int64{0, 1, 2})
		if out != nil {
			if tt, ok := out.(*tensor.Tensor); ok {
				_ = tt.Close()
			}
		}
		return err
	}

	if err := runInfer(); err != nil {
		t.Fatalf("Infer pertama: %v", err)
	}
	if calls != 1 {
		t.Fatalf("infer calls=%d want 1", calls)
	}
	if used := budget.Stats().Usage.RequestStaging; used != 0 {
		t.Fatalf("usage setelah Infer=%d want 0 (sudah dilepas)", used)
	}

	// Tahan 200 byte dari luar: 200 + 512 > 600, Infer berikutnya harus
	// ditolak admission control tanpa menjalankan fungsi inferensi.
	hold, err := budget.Reserve(context.Background(), memory.MemoryRequestStage, 200)
	if err != nil {
		t.Fatal(err)
	}
	err = runInfer()
	if err == nil {
		t.Fatal("Infer dengan budget penuh harus gagal")
	}
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("Infer error=%v want ErrMemoryLimit", err)
	}
	if calls != 1 {
		t.Fatalf("infer calls=%d want tetap 1 (infer tidak dijalankan)", calls)
	}
	if err := hold.Release(); err != nil {
		t.Fatal(err)
	}
	if err := runInfer(); err != nil {
		t.Fatalf("Infer setelah hold dilepas: %v", err)
	}
	if calls != 2 {
		t.Fatalf("infer calls=%d want 2", calls)
	}
}
