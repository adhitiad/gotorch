// Suite lifecycle executor ONNX (T25.5): repeated-run isolation, retain/
// release balance, output ownership, failure recovery, concurrent use, and
// bounded memory over long repeated runs. Dokumentasi kontrak:
// docs/runtime/ONNX_EXECUTOR_LIFECYCLE.md.
package interop

import (
	"context"
	"errors"
	"io"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// countingStorage membungkus heap storage dan menghitung Retain/Release
// pada semua handle turunannya, untuk membuktikan keseimbangan lifecycle.
type countingStorage struct {
	inner    storage.Storage
	retains  *atomic.Int64
	releases *atomic.Int64
	gaveUp   atomic.Bool
}

func (s *countingStorage) ReadAt(p []byte, off int64) (int, error)  { return s.inner.ReadAt(p, off) }
func (s *countingStorage) WriteAt(p []byte, off int64) (int, error) { return s.inner.WriteAt(p, off) }
func (s *countingStorage) Size() int64                              { return s.inner.Size() }

func (s *countingStorage) Retain() (storage.Storage, error) {
	handle, err := s.inner.Retain()
	if err != nil {
		return nil, err
	}
	s.retains.Add(1)
	return &countingStorage{inner: handle, retains: s.retains, releases: s.releases}, nil
}

func (s *countingStorage) Release() error {
	if s.gaveUp.Swap(true) {
		return errs.ErrStorageReleased
	}
	s.releases.Add(1)
	return s.inner.Release()
}

var _ storage.Storage = (*countingStorage)(nil)
var _ io.ReaderAt = (*countingStorage)(nil)

type countingAllocator struct {
	retains  *atomic.Int64
	releases *atomic.Int64
}

func (a *countingAllocator) Allocate(ctx context.Context, size int64) (storage.Storage, error) {
	handle, err := storage.NewHeapAllocator().Allocate(ctx, size)
	if err != nil {
		return nil, err
	}
	return &countingStorage{inner: handle, retains: a.retains, releases: a.releases}, nil
}

func newCountingCounters() (*atomic.Int64, *atomic.Int64) {
	return new(atomic.Int64), new(atomic.Int64)
}

func newLifecycleModel(t *testing.T, allocator storage.Allocator) (*ONNXModel, *tensor.Tensor) {
	t.Helper()
	model := newTestONNXModelAdd()
	w, err := tensor.NewTensorWithAllocator(allocator, dtype.Float32, 2, 2)
	if err != nil {
		t.Fatalf("NewTensorWithAllocator(w): %v", err)
	}
	if err := tensor.Write(w, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("Write(w): %v", err)
	}
	model.initializers["w"] = w
	return model, w
}

func newLifecycleInput(t *testing.T, allocator storage.Allocator, values []float32) *tensor.Tensor {
	t.Helper()
	x, err := tensor.NewTensorWithAllocator(allocator, dtype.Float32, 2, 2)
	if err != nil {
		t.Fatalf("NewTensorWithAllocator(x): %v", err)
	}
	if err := tensor.Write(x, values); err != nil {
		t.Fatalf("Write(x): %v", err)
	}
	return x
}

func readOutput(t *testing.T, outputs map[string]*tensor.Tensor) []float32 {
	t.Helper()
	out, ok := outputs["y"]
	if !ok {
		t.Fatal("output y not found")
	}
	vals, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read(output): %v", err)
	}
	return vals
}

func closeOutputs(outputs map[string]*tensor.Tensor) {
	for _, out := range outputs {
		_ = out.Close()
	}
}

func TestONNXExecutorRepeatedRunsIsolated(t *testing.T) {
	heap := storage.NewHeapAllocator()
	model, w := newLifecycleModel(t, heap)
	defer w.Close()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// Run pertama menghasilkan output yang tetap valid dan tidak berubah
	// setelah Run berikutnya dengan input berbeda memakai executor sama.
	x1 := newLifecycleInput(t, heap, []float32{10, 20, 30, 40})
	defer x1.Close()
	out1, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x1})
	if err != nil {
		t.Fatalf("Run #1: %v", err)
	}

	x2 := newLifecycleInput(t, heap, []float32{100, 200, 300, 400})
	defer x2.Close()
	out2, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x2})
	if err != nil {
		t.Fatalf("Run #2: %v", err)
	}
	defer closeOutputs(out2)

	if got, want := readOutput(t, out1), []float32{11, 22, 33, 44}; !equalFloat32(got, want) {
		t.Fatalf("output #1 setelah Run #2 = %v, want %v", got, want)
	}
	if got, want := readOutput(t, out2), []float32{101, 202, 303, 404}; !equalFloat32(got, want) {
		t.Fatalf("output #2 = %v, want %v", got, want)
	}
	// Menutup output #1 (milik pemanggil) tidak boleh merusak executor.
	closeOutputs(out1)
	out3, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x1})
	if err != nil {
		t.Fatalf("Run #3 setelah output pemanggil ditutup: %v", err)
	}
	defer closeOutputs(out3)
	if got, want := readOutput(t, out3), []float32{11, 22, 33, 44}; !equalFloat32(got, want) {
		t.Fatalf("output #3 = %v, want %v", got, want)
	}
}

func TestONNXExecutorRetainBalance(t *testing.T) {
	inRetains, inReleases := newCountingCounters()
	wRetains, wReleases := newCountingCounters()
	model, w := newLifecycleModel(t, &countingAllocator{retains: wRetains, releases: wReleases})
	x := newLifecycleInput(t, &countingAllocator{retains: inRetains, releases: inReleases}, []float32{10, 20, 30, 40})

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	for i := 0; i < 20; i++ {
		outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
		if err != nil {
			t.Fatalf("Run #%d: %v", i, err)
		}
		closeOutputs(outputs)
	}
	if err := executor.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Setiap Run me-retain input dan initializer tepat satu kali dan
	// me-release kembali handle tersebut sebelum kembali.
	if got := inRetains.Load(); got != 20 {
		t.Fatalf("input retains = %d, want 20", got)
	}
	if got := inReleases.Load(); got != 20 {
		t.Fatalf("input releases = %d, want 20 (seimbang sebelum input pemanggil ditutup)", got)
	}
	if got := wRetains.Load(); got != 20 {
		t.Fatalf("initializer retains = %d, want 20", got)
	}
	if got := wReleases.Load(); got != 20 {
		t.Fatalf("initializer releases = %d, want 20", got)
	}
	if err := x.Close(); err != nil {
		t.Fatalf("Close(x): %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close(w): %v", err)
	}
	if got := inReleases.Load(); got != inRetains.Load()+1 {
		t.Fatalf("setelah Close(x): releases = %d, retains = %d, want releases == retains+1", got, inRetains.Load())
	}
	if got := wReleases.Load(); got != wRetains.Load()+1 {
		t.Fatalf("setelah Close(w): releases = %d, retains = %d, want releases == retains+1", got, wRetains.Load())
	}
}

func TestONNXExecutorCloseSemantics(t *testing.T) {
	heap := storage.NewHeapAllocator()
	model, w := newLifecycleModel(t, heap)
	defer w.Close()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	x := newLifecycleInput(t, heap, []float32{10, 20, 30, 40})
	defer x.Close()

	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if err := executor.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := executor.Close(); err != nil {
		t.Fatalf("Close kedua harus idempotent: %v", err)
	}
	// Output yang sudah dikembalikan tetap valid setelah executor ditutup.
	if got, want := readOutput(t, outputs), []float32{11, 22, 33, 44}; !equalFloat32(got, want) {
		t.Fatalf("output setelah Close = %v, want %v", got, want)
	}
	closeOutputs(outputs)

	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Run setelah Close: got %v, want ErrInvalidState", err)
	}
}

func TestONNXExecutorFailureRecovery(t *testing.T) {
	heap := storage.NewHeapAllocator()
	model, w := newLifecycleModel(t, heap)
	defer w.Close()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	// Kegagalan bentuk pada Run pertama.
	bad, err := tensor.NewTensor(dtype.Float32, 3, 3)
	if err != nil {
		t.Fatalf("NewTensor(bad): %v", err)
	}
	defer bad.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": bad}); err == nil {
		t.Fatal("Run dengan bentuk salah harus gagal")
	}

	// Kegagalan pembatalan context.
	x := newLifecycleInput(t, heap, []float32{10, 20, 30, 40})
	defer x.Close()
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := executor.Run(cancelled, map[string]*tensor.Tensor{"x": x}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run dengan context batal: got %v, want context.Canceled", err)
	}

	// Executor tetap dapat dipakai setelah kedua kegagalan.
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run setelah kegagalan: %v", err)
	}
	defer closeOutputs(outputs)
	if got, want := readOutput(t, outputs), []float32{11, 22, 33, 44}; !equalFloat32(got, want) {
		t.Fatalf("output setelah recovery = %v, want %v", got, want)
	}
}

func TestONNXExecutorCreateDestroyLoop(t *testing.T) {
	heap := storage.NewHeapAllocator()
	for i := 0; i < 20; i++ {
		model, w := newLifecycleModel(t, heap)
		executor, err := NewONNXExecutor(model, testCPUBackend{})
		if err != nil {
			t.Fatalf("iterasi %d NewONNXExecutor: %v", i, err)
		}
		x := newLifecycleInput(t, heap, []float32{1, 2, 3, 4})
		outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
		if err != nil {
			t.Fatalf("iterasi %d Run: %v", i, err)
		}
		closeOutputs(outputs)
		if err := x.Close(); err != nil {
			t.Fatalf("iterasi %d Close(x): %v", i, err)
		}
		if err := executor.Close(); err != nil {
			t.Fatalf("iterasi %d Close: %v", i, err)
		}
		if err := w.Close(); err != nil {
			t.Fatalf("iterasi %d Close(w): %v", i, err)
		}
	}
}

func TestONNXExecutorConcurrentRuns(t *testing.T) {
	heap := storage.NewHeapAllocator()
	model, w := newLifecycleModel(t, heap)
	defer w.Close()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	const goroutines = 8
	const runsPerGoroutine = 10
	var wg sync.WaitGroup
	errsCh := make(chan error, goroutines*runsPerGoroutine)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			base := float32(g * 100)
			x, err := tensor.NewTensor(dtype.Float32, 2, 2)
			if err != nil {
				errsCh <- err
				return
			}
			defer x.Close()
			if err := tensor.Write(x, []float32{base, base + 1, base + 2, base + 3}); err != nil {
				errsCh <- err
				return
			}
			want := []float32{base + 1, base + 3, base + 5, base + 7}
			for i := 0; i < runsPerGoroutine; i++ {
				outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
				if err != nil {
					errsCh <- err
					return
				}
				out, ok := outputs["y"]
				if !ok {
					closeOutputs(outputs)
					errsCh <- errors.New("output y not found")
					return
				}
				vals, err := tensor.Read[float32](out)
				closeOutputs(outputs)
				if err != nil {
					errsCh <- err
					return
				}
				if !equalFloat32(vals, want) {
					errsCh <- errors.New("concurrent run output mismatch")
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		t.Fatalf("concurrent run: %v", err)
	}
}
