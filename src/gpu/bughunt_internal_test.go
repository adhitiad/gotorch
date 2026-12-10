package gpu

import (
	"context"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
)

func bughuntTransferer(t *testing.T) *Transferer {
	t.Helper()
	budget, err := accelerator.NewBudget(accelerator.ResourceLimits{MaxBytes: 1 << 30, MaxBuffers: 1024, MaxOperations: 1024})
	if err != nil {
		t.Fatal(err)
	}
	cfg := DefaultConfig()
	cfg.Enabled = true
	cfg.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	return &Transferer{config: cfg, budget: budget}
}

func bughuntBuffer(t *testing.T, tr *Transferer, numel int64) *DeviceTensor {
	t.Helper()
	buf, _, err := tr.AllocateDeviceBuffer(context.Background(), dtype.Float32, numel)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = buf.Close() })
	return buf
}

// Bug hunt F3: numel*width yang overflow int64 tidak boleh lolos
// batas MaxBytes sebagai alokasi 0 byte yang "sukses".
func TestBughuntAllocateDeviceBufferOverflow(t *testing.T) {
	tr := bughuntTransferer(t)
	buf, _, err := tr.AllocateDeviceBuffer(context.Background(), dtype.Float64, 1<<61)
	if err == nil {
		_ = buf.Close()
		t.Fatal("overflowing allocation accepted, want error")
	}
}

// Bug hunt F1/F2: kernel dan handle hasil Retain tidak boleh race
// dengan Close/WriteAt/Snapshot pada buffer yang sama. Test ini
// adalah regresi untuk -race CI; secara fungsional tidak boleh panic.
func TestBughuntKernelConcurrentCloseNoPanic(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	sh, err := shape.New(1024)
	if err != nil {
		t.Fatal(err)
	}
	left := bughuntBuffer(t, tr, 1024)
	right := bughuntBuffer(t, tr, 1024)
	out := bughuntBuffer(t, tr, 1024)
	kernels := NewKernelSet()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			_ = kernels.Elementwise(ctx, compute.OpAdd, dtype.Float32, left, sh, right, sh, out, sh)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			_, _ = out.SnapshotBytes(ctx)
			_, _ = left.WriteAt([]byte{0, 0, 0, 0}, 0)
		}
	}()
	wg.Wait()
}

// Bug hunt F2: dua handle hasil Retain berbagi backing array; akses
// konkuren lewat kedua handle harus tersinkronisasi (race-free di CI).
func TestBughuntRetainHandlesConcurrentAccess(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	buf := bughuntBuffer(t, tr, 256)
	retainedStorage, err := buf.Retain()
	if err != nil {
		t.Fatal(err)
	}
	retained, ok := retainedStorage.(*DeviceTensor)
	if !ok {
		t.Fatalf("Retain type %T", retainedStorage)
	}
	defer retained.Close()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			_, _ = buf.WriteAt([]byte{1, 2, 3, 4}, 0)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			_, _ = retained.SnapshotBytes(ctx)
			_, _ = retained.WriteAt([]byte{5, 6, 7, 8}, 4)
		}
	}()
	wg.Wait()
}
