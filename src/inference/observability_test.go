package inference

import (
	"context"
	"os"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
)

func TestModelObservabilityCombinesStorageAndBudget(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	fileSize := info.Size()

	before := ModelObservability(nil)
	if before.Budget != nil {
		t.Fatal("baseline observability tanpa model tidak boleh memiliki budget")
	}

	modelBudget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		HeapBytes:          1 << 30,
		MappedVirtualBytes: 1 << 30,
	}})
	if err != nil {
		t.Fatal(err)
	}
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Budget: modelBudget}, true)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}

	during := ModelObservability(model)
	if during.Budget == nil {
		t.Fatal("observability model tidak memiliki budget counters")
	}
	if during.Budget.Usage.MappedVirtualBytes != fileSize {
		t.Fatalf("budget mapped=%d want ukuran file %d", during.Budget.Usage.MappedVirtualBytes, fileSize)
	}
	if during.Budget.Usage.HeapBytes <= 0 {
		t.Fatalf("budget heap=%d want > 0", during.Budget.Usage.HeapBytes)
	}
	if during.Budget.Reservations < 2 {
		t.Fatalf("budget reservations=%d want >= 2 (mapped+heap)", during.Budget.Reservations)
	}
	if delta := during.Storage.OutstandingHandles - before.Storage.OutstandingHandles; delta != 2 {
		t.Fatalf("outstanding handles delta=%d want 2 (residency base + handle file GGUF)", delta)
	}
	if runtime.GOOS == "windows" || runtime.GOOS == "linux" {
		if delta := during.Storage.OpenMappings - before.Storage.OpenMappings; delta != 1 {
			t.Fatalf("open mappings delta=%d want 1", delta)
		}
		if delta := during.Storage.MappedBytes - before.Storage.MappedBytes; delta != fileSize {
			t.Fatalf("mapped bytes delta=%d want ukuran file %d", delta, fileSize)
		}
	}

	// Sesi pada model yang sama melaporkan storage global yang sama,
	// digabungkan dengan budget per-request miliknya sendiri.
	sessionBudget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{
		RequestStaging: 1024,
	}})
	if err != nil {
		t.Fatal(err)
	}
	sess, err := NewModelSessionWithOptions(model, SessionOptions{MaxBatch: 1, Budget: sessionBudget, RequestBytes: 512})
	if err != nil {
		t.Fatalf("NewModelSessionWithOptions: %v", err)
	}
	sessObs := sess.Observability()
	if sessObs.Budget == nil {
		t.Fatal("observability sesi tidak memiliki budget counters")
	}
	if sessObs.Budget.Usage.RequestStaging != 0 {
		t.Fatalf("session staging usage=%d want 0 sebelum Infer", sessObs.Budget.Usage.RequestStaging)
	}
	if sessObs.Storage != during.Storage {
		t.Fatalf("storage counters sesi/model berbeda: sesi=%+v model=%+v", sessObs.Storage, during.Storage)
	}
	if err := sess.Close(); err != nil {
		t.Fatalf("session Close: %v", err)
	}

	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("model Close: %v", err)
	}
	after := ModelObservability(model)
	if after.Budget == nil {
		t.Fatal("observability setelah Close kehilangan budget counters")
	}
	if after.Budget.Usage.HeapBytes != 0 || after.Budget.Usage.MappedVirtualBytes != 0 {
		t.Fatalf("budget usage setelah Close tidak bersih: %+v", after.Budget.Usage)
	}
	if after.Storage != before.Storage {
		t.Fatalf("storage counters tidak kembali ke baseline: before=%+v after=%+v", before.Storage, after.Storage)
	}
}
