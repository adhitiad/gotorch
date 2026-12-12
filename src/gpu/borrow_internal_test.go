package gpu

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"runtime"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

// Test borrow/drop/lifetime DeviceTensor (referensi GPU): slice pinjaman
// hanya hidup selama callback, Close menunggu borrow selesai, dan
// Retain berbagi satu reservasi budget (tidak terhitung ganda).

func f32Bytes(values ...float32) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func TestDeviceTensorWithBytesBorrowSemantics(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	buf, _, err := tr.WriteDeviceBuffer(ctx, dtype.Float32, f32Bytes(1.5, -2.5, 3))
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	if err := buf.WithBytes(ctx, func(data []byte) error {
		if got := math.Float32frombits(binary.LittleEndian.Uint32(data)); got != 1.5 {
			t.Fatalf("borrowed[0] = %v, want 1.5", got)
		}
		binary.LittleEndian.PutUint32(data[4:], math.Float32bits(9))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := buf.WithBytesMut(ctx, func(data []byte) error {
		binary.LittleEndian.PutUint32(data[8:], math.Float32bits(-7))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	snapshot, err := buf.SnapshotBytes(ctx)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1.5, 9, -7}
	for i, w := range want {
		if got := math.Float32frombits(binary.LittleEndian.Uint32(snapshot[i*4:])); got != w {
			t.Fatalf("snapshot[%d] = %v, want %v", i, got, w)
		}
	}
	if err := buf.WithBytes(ctx, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil callback error = %v, want ErrInvalidArgument", err)
	}
	if err := buf.Close(); err != nil {
		t.Fatal(err)
	}
	if err := buf.WithBytes(ctx, func([]byte) error { return nil }); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("borrow after Close error = %v, want ErrInvalidState", err)
	}
}

func TestDeviceTensorCloseWaitsForBorrow(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	buf := bughuntBuffer(t, tr, 4)
	entered := make(chan struct{})
	release := make(chan struct{})
	borrowDone := make(chan error, 1)
	go func() {
		borrowDone <- buf.WithBytes(ctx, func([]byte) error {
			close(entered)
			<-release
			return nil
		})
	}()
	<-entered
	closeDone := make(chan error, 1)
	go func() { closeDone <- buf.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close completed (%v) while a borrow was still active", err)
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	if err := <-borrowDone; err != nil {
		t.Fatalf("borrow: %v", err)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close after borrow ended: %v", err)
	}
}

func TestDeviceTensorRetainReservesBudgetOnce(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	buf, _, err := tr.AllocateDeviceBuffer(ctx, dtype.Float32, 8)
	if err != nil {
		t.Fatal(err)
	}
	usage := tr.Usage()
	if usage.Bytes != 32 || usage.Buffers != 1 {
		t.Fatalf("usage after allocate = %+v, want 32 bytes / 1 buffer", usage)
	}
	retainedStorage, err := buf.Retain()
	if err != nil {
		t.Fatal(err)
	}
	retained, ok := retainedStorage.(*DeviceTensor)
	if !ok {
		t.Fatalf("Retain type %T", retainedStorage)
	}
	usage = tr.Usage()
	if usage.Bytes != 32 || usage.Buffers != 1 {
		t.Fatalf("usage after Retain = %+v, want still 32 bytes / 1 buffer (shared reservation)", usage)
	}
	if err := buf.Close(); err != nil {
		t.Fatal(err)
	}
	usage = tr.Usage()
	if usage.Bytes != 32 || usage.Buffers != 1 {
		t.Fatalf("usage after closing original = %+v, want reservation held by retained handle", usage)
	}
	if _, err := retained.SnapshotBytes(ctx); err != nil {
		t.Fatalf("retained handle unreadable after original Close: %v", err)
	}
	if err := retained.Close(); err != nil {
		t.Fatal(err)
	}
	usage = tr.Usage()
	if usage.Bytes != 0 || usage.Buffers != 0 {
		t.Fatalf("usage after final drop = %+v, want zero", usage)
	}
}

func TestGPUKernelElementwiseInPlaceAndZeroAllocs(t *testing.T) {
	ctx := context.Background()
	tr := bughuntTransferer(t)
	buf, _, err := tr.WriteDeviceBuffer(ctx, dtype.Float32, f32Bytes(1, -2, 3, -4))
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	sh, err := shape.New(4)
	if err != nil {
		t.Fatal(err)
	}
	kernels := NewKernelSet()
	// In-place: input dan output adalah handle yang sama.
	if err := kernels.Elementwise(ctx, compute.OpNeg, dtype.Float32, buf, sh, nil, shape.Shape{}, buf, sh); err != nil {
		t.Fatal(err)
	}
	snapshot, err := buf.SnapshotBytes(ctx)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{-1, 2, -3, 4}
	for i, w := range want {
		if got := math.Float32frombits(binary.LittleEndian.Uint32(snapshot[i*4:])); got != w {
			t.Fatalf("in-place Neg[%d] = %v, want %v", i, got, w)
		}
	}

	// Jalur borrow kernel tidak menyalin snapshot dan tidak
	// mengalokasikan per elemen: alokasi per panggilan nyaris nol.
	const n = 16384
	big, _, err := tr.AllocateDeviceBuffer(ctx, dtype.Float32, n)
	if err != nil {
		t.Fatal(err)
	}
	defer big.Close()
	bigShape, err := shape.New(n)
	if err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	const runs = 20
	for i := 0; i < runs; i++ {
		if err := kernels.Elementwise(ctx, compute.OpNeg, dtype.Float32, big, bigShape, nil, shape.Shape{}, big, bigShape); err != nil {
			t.Fatal(err)
		}
	}
	runtime.ReadMemStats(&after)
	perRun := (after.TotalAlloc - before.TotalAlloc) / runs
	// Jalur snapshot lama menyalin 64 KiB per panggilan pada ukuran ini;
	// jalur borrow hanya mengalokasikan struktur kunci kecil.
	if perRun > 16*1024 {
		t.Fatalf("Elementwise in-place bytes/run = %d, want <= %d (borrowed path must not snapshot-copy)", perRun, 16*1024)
	}
}
