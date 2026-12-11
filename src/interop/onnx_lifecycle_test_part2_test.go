package interop

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestONNXExecutorConcurrentClose(t *testing.T) {
	heap := storage.NewHeapAllocator()
	model, w := newLifecycleModel(t, heap)
	defer w.Close()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	x := newLifecycleInput(t, heap, []float32{10, 20, 30, 40})
	defer x.Close()

	var wg sync.WaitGroup
	stop := make(chan struct{})
	var badRuns atomic.Int64
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
				if err != nil {
					if errors.Is(err, errs.ErrInvalidState) {
						return
					}
					badRuns.Add(1)
					return
				}
				closeOutputs(outputs)
			}
		}()
	}
	time.Sleep(20 * time.Millisecond)
	if err := executor.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	close(stop)
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatal("goroutine Run tidak berhenti setelah Close (deadlock?)")
	}
	if got := badRuns.Load(); got != 0 {
		t.Fatalf("Run gagal dengan error selain ErrInvalidState sebanyak %d kali", got)
	}
}

func TestONNXExecutorRepeatedRunMemoryBounded(t *testing.T) {
	// Model dedicated berbentuk 256x256 (256 KiB per tensor float32) agar
	// handle retained yang bocor terlihat sebagai pertumbuhan heap yang
	// sebanding dengan ukuran iterasi.
	const dim = 256
	ones := make([]float32, dim*dim)
	for i := range ones {
		ones[i] = 1
	}
	model := newTestONNXModelAdd()
	model.Inputs[0].Shape = []int64{dim, dim}
	model.Outputs[0].Shape = []int64{dim, dim}
	w, err := tensor.NewTensor(dtype.Float32, dim, dim)
	if err != nil {
		t.Fatalf("NewTensor(w besar): %v", err)
	}
	defer w.Close()
	if err := tensor.Write(w, ones); err != nil {
		t.Fatalf("Write(w besar): %v", err)
	}
	model.initializers["w"] = w

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	runOnce := func() {
		x, err := tensor.NewTensor(dtype.Float32, dim, dim)
		if err != nil {
			t.Fatalf("NewTensor(input besar): %v", err)
		}
		defer x.Close()
		if err := tensor.Write(x, ones); err != nil {
			t.Fatalf("Write(input besar): %v", err)
		}
		outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		defer closeOutputs(outputs)
		vals, err := tensor.Read[float32](outputs["y"])
		if err != nil {
			t.Fatalf("Read(output): %v", err)
		}
		if len(vals) != dim*dim || vals[0] != 2 {
			t.Fatalf("output tidak valid: len=%d first=%v", len(vals), vals[:1])
		}
	}

	for i := 0; i < 10; i++ { // warmup
		runOnce()
	}
	runtime.GC()
	runtime.GC()
	var baseline runtime.MemStats
	runtime.ReadMemStats(&baseline)

	for i := 0; i < 100; i++ {
		runOnce()
	}
	runtime.GC()
	runtime.GC()
	var after runtime.MemStats
	runtime.ReadMemStats(&after)

	delta := int64(after.HeapAlloc) - int64(baseline.HeapAlloc)
	t.Logf("heapAlloc baseline=%d after=%d delta=%d bytes (100 runs x ~256KiB input)", baseline.HeapAlloc, after.HeapAlloc, delta)
	// Batas longgar: kebocoran retain per Run akan menahan ~256 KiB per
	// iterasi (input) di heap, jauh di atas ambang ini setelah 100 iterasi.
	if delta > 16<<20 {
		t.Fatalf("pertumbuhan heap setelah 100 repeated runs = %d bytes, melebihi batas 16 MiB", delta)
	}
}

func equalFloat32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
