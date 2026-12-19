package hybrid_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu/hybrid"
)

func testConfig() hybrid.Config {
	cfg := hybrid.DefaultConfig()
	cfg.SlabBytes = 16 << 10
	cfg.Alignment = 256
	return cfg
}

func TestAllocatePinnedBufferPlacementAndAlignment(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()

	buf, err := arena.Allocate(4096)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	if got := buf.Placement().Kind; got != accelerator.PlacementPinned {
		t.Fatalf("placement kind = %v, want pinned", got)
	}
	if buf.Placement().Device != hybrid.HostDevice {
		t.Fatalf("pinned device = %+v, want host device", buf.Placement().Device)
	}
	if buf.Bytes() != 4096 {
		t.Fatalf("bytes = %d, want 4096", buf.Bytes())
	}
	desc := buf.Descriptor()
	if err := desc.Validate(); err != nil {
		t.Fatalf("descriptor invalid: %v", err)
	}
	if desc.Ownership != accelerator.OwnershipAdapter {
		t.Fatalf("ownership = %v, want adapter", desc.Ownership)
	}

	if err := buf.WithBytesMut(context.Background(), func(b []byte) error {
		if len(b) != 4096 {
			t.Fatalf("len = %d, want 4096", len(b))
		}
		if uintptr(unsafe.Pointer(&b[0]))%256 != 0 {
			t.Fatalf("pinned slice address %p is not 256-byte aligned", &b[0])
		}
		for i := range b {
			b[i] = byte(i)
		}
		return nil
	}); err != nil {
		t.Fatalf("WithBytesMut: %v", err)
	}

	if err := buf.WithBytes(context.Background(), func(b []byte) error {
		for i := range b {
			if b[i] != byte(i) {
				t.Fatalf("byte %d = %d, want %d", i, b[i], byte(i))
			}
		}
		return nil
	}); err != nil {
		t.Fatalf("WithBytes: %v", err)
	}

	usage := arena.Usage()
	if usage.Bytes != 4096 || usage.Buffers != 1 {
		t.Fatalf("usage = %+v, want 4096 bytes / 1 buffer", usage)
	}
	if err := buf.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := buf.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if usage := arena.Usage(); usage.Bytes != 0 || usage.Buffers != 0 {
		t.Fatalf("usage after Close = %+v, want zero", usage)
	}
}

func TestBorrowExclusionAndZeroCopyAddressStability(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	buf, err := arena.Allocate(1024)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer buf.Close()

	var first, second uintptr
	if err := buf.WithBytes(context.Background(), func(b []byte) error {
		first = uintptr(unsafe.Pointer(&b[0]))
		return nil
	}); err != nil {
		t.Fatalf("WithBytes: %v", err)
	}
	if err := buf.WithBytes(context.Background(), func(b []byte) error {
		second = uintptr(unsafe.Pointer(&b[0]))
		return nil
	}); err != nil {
		t.Fatalf("WithBytes: %v", err)
	}
	if first == 0 || first != second {
		t.Fatalf("borrow addresses = %x, %x; want same non-zero zero-copy address", first, second)
	}

	entered := make(chan struct{})
	release := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		if err := buf.WithBytes(context.Background(), func([]byte) error {
			close(entered)
			<-release
			return nil
		}); err != nil {
			t.Errorf("read borrow: %v", err)
		}
	}()
	<-entered

	// Shared read borrows may overlap.
	if err := buf.WithBytes(context.Background(), func([]byte) error { return nil }); err != nil {
		t.Fatalf("second read borrow: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		errCh <- buf.WithBytesMut(ctx, func([]byte) error { return nil })
	}()
	select {
	case err := <-errCh:
		t.Fatalf("exclusive borrow succeeded while read borrow active: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled exclusive borrow err = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("exclusive borrow did not observe context cancellation")
	}

	close(release)
	wg.Wait()

	// Exclusive borrow runs after readers release.
	if err := buf.WithBytesMut(context.Background(), func([]byte) error { return nil }); err != nil {
		t.Fatalf("exclusive borrow after readers: %v", err)
	}
}

func TestCloseWaitsForActiveBorrows(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	buf, err := arena.Allocate(512)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	entered := make(chan struct{})
	release := make(chan struct{})
	borrowDone := make(chan error, 1)
	go func() {
		borrowDone <- buf.WithBytes(context.Background(), func(b []byte) error {
			b[0] = 0x5a
			close(entered)
			<-release
			if b[0] != 0x5a {
				t.Error("memory changed under active borrow")
			}
			return nil
		})
	}()
	<-entered

	closeDone := make(chan error, 1)
	go func() { closeDone <- buf.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned while borrow active: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	if err := buf.WithBytes(context.Background(), func([]byte) error { return nil }); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("borrow during closing err = %v, want ErrInvalidState", err)
	}
	close(release)
	if err := <-borrowDone; err != nil {
		t.Fatalf("borrow err: %v", err)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close err: %v", err)
	}
	if usage := arena.Usage(); usage.Bytes != 0 {
		t.Fatalf("usage after Close = %+v, want zero", usage)
	}
}

type chanCompletion struct {
	done chan struct{}
	err  error
	ctx  context.Context
}

func (c *chanCompletion) Wait(ctx context.Context) error {
	c.ctx = ctx
	<-c.done
	return c.err
}

func TestWithTaskHoldsMemoryUntilCompletion(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	buf, err := arena.Allocate(768)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	completion := &chanCompletion{done: make(chan struct{})}
	taskDone := make(chan error, 1)

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		taskDone <- buf.WithTask(ctx, true, func(b []byte) (hybrid.Completion, error) {
			if len(b) != 768 {
				t.Errorf("task slice len = %d, want 768", len(b))
			}
			copy(b, "device-payload")
			return completion, nil
		})
	}()

	// Caller cancellation during device work must not release the borrow.
	time.Sleep(10 * time.Millisecond)
	cancel()

	closeDone := make(chan error, 1)
	go func() { closeDone <- buf.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned before task completion: %v", err)
	case <-time.After(20 * time.Millisecond):
	}

	close(completion.done)
	if err := <-taskDone; err != nil {
		t.Fatalf("WithTask err: %v", err)
	}
	if _, ok := completion.ctx.Deadline(); ok {
		t.Fatal("task wait context unexpectedly has deadline")
	}
	if completion.ctx.Err() != nil {
		t.Fatalf("task wait context err = %v, want detached cancellation", completion.ctx.Err())
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close err: %v", err)
	}
}

func TestWithTaskReleasesBorrowOnErrorAndReportsCompletionError(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	buf, err := arena.Allocate(256)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer buf.Close()

	launchErr := errors.New("launch failed")
	if err := buf.WithTask(context.Background(), true, func([]byte) (hybrid.Completion, error) {
		return nil, launchErr
	}); !errors.Is(err, launchErr) {
		t.Fatalf("WithTask err = %v, want launch error", err)
	}
	if err := buf.WithBytesMut(context.Background(), func([]byte) error { return nil }); err != nil {
		t.Fatalf("borrow after failed task: %v", err)
	}

	waitErr := errors.New("device lost")
	if err := buf.WithTask(context.Background(), false, func([]byte) (hybrid.Completion, error) {
		done := make(chan struct{})
		close(done)
		return &chanCompletion{done: done, err: waitErr}, nil
	}); !errors.Is(err, waitErr) {
		t.Fatalf("WithTask err = %v, want completion error", err)
	}
	if err := buf.WithBytesMut(context.Background(), func([]byte) error { return nil }); err != nil {
		t.Fatalf("borrow after failed completion: %v", err)
	}
	if err := buf.WithTask(context.Background(), false, func([]byte) (hybrid.Completion, error) {
		return nil, nil
	}); err != nil {
		t.Fatalf("task without completion: %v", err)
	}
}

func TestLimitArenaReusesSlabsAndCloseSemantics(t *testing.T) {
	cfg := testConfig()
	cfg.Limits.MaxBytes = 4096
	cfg.Limits.MaxBuffers = 2
	arena, err := hybrid.NewArena(cfg)
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	first, err := arena.Allocate(3072)
	if err != nil {
		t.Fatalf("Allocate first: %v", err)
	}
	if _, err := arena.Allocate(2048); !errors.Is(err, accelerator.ErrAllocationLimit) {
		t.Fatalf("oversized allocation err = %v, want ErrAllocationLimit", err)
	}
	second, err := arena.Allocate(1024)
	if err != nil {
		t.Fatalf("Allocate second: %v", err)
	}
	if _, err := arena.Allocate(1); !errors.Is(err, accelerator.ErrAllocationLimit) {
		t.Fatalf("over-buffer allocation err = %v, want ErrAllocationLimit", err)
	}

	if err := arena.Close(); err != nil {
		t.Fatalf("Arena.Close: %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("second Arena.Close: %v", err)
	}
	if _, err := arena.Allocate(64); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("allocate after close err = %v, want ErrInvalidState", err)
	}
	// Existing leases stay valid until individually closed.
	if err := second.WithBytes(context.Background(), func(b []byte) error {
		b[len(b)-1] = 7
		return nil
	}); err != nil {
		t.Fatalf("borrow after arena close: %v", err)
	}
	if err := second.Close(); err != nil {
		t.Fatalf("second.Close: %v", err)
	}
	if err := first.Close(); err != nil {
		t.Fatalf("first.Close: %v", err)
	}
	if usage := arena.Usage(); usage.Bytes != 0 || usage.Buffers != 0 {
		t.Fatalf("usage after leases closed = %+v, want zero", usage)
	}
}

func TestAllocateValidationAndReuse(t *testing.T) {
	cfg := hybrid.DefaultConfig()
	cfg.Alignment = 3
	if _, err := hybrid.NewArena(cfg); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-power-of-two alignment err = %v, want ErrInvalidArgument", err)
	}
	cfg = hybrid.DefaultConfig()
	cfg.SlabBytes = 16
	if _, err := hybrid.NewArena(cfg); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("slab smaller than alignment err = %v, want ErrInvalidArgument", err)
	}

	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	if _, err := arena.Allocate(0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero-size allocation err = %v, want ErrInvalidArgument", err)
	}
	if _, err := arena.Allocate(-8); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative allocation err = %v, want ErrInvalidArgument", err)
	}
	first, err := arena.Allocate(2048)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	if err := first.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Freed span must be reusable without growing the budget.
	for i := 0; i < 8; i++ {
		buf, err := arena.Allocate(2048)
		if err != nil {
			t.Fatalf("reuse allocate %d: %v", i, err)
		}
		if err := buf.Close(); err != nil {
			t.Fatalf("reuse close %d: %v", i, err)
		}
	}
	if usage := arena.Usage(); usage.Bytes != 0 || usage.Buffers != 0 {
		t.Fatalf("usage = %+v, want zero", usage)
	}
}

func TestBorrowRejectsInvalidArguments(t *testing.T) {
	arena, err := hybrid.NewArena(testConfig())
	if err != nil {
		t.Fatalf("NewArena: %v", err)
	}
	defer arena.Close()
	buf, err := arena.Allocate(128)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer buf.Close()
	if err := buf.WithBytes(context.Background(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil callback err = %v, want ErrInvalidArgument", err)
	}
	var nilCtx context.Context
	if err := buf.WithBytes(nilCtx, func([]byte) error { return nil }); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context err = %v, want ErrInvalidArgument", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := buf.WithBytes(ctx, func([]byte) error { return nil }); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled borrow err = %v, want context.Canceled", err)
	}
	if err := buf.WithTask(context.Background(), true, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil task callback err = %v, want ErrInvalidArgument", err)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("callback panic was swallowed")
			}
		}()
		_ = buf.WithBytesMut(context.Background(), func(b []byte) error {
			b[0] = 1
			panic("callback failure")
		})
	}()
	if err := buf.WithBytesMut(context.Background(), func(b []byte) error {
		if b[0] != 1 {
			t.Fatalf("byte = %d, want 1", b[0])
		}
		return nil
	}); err != nil {
		t.Fatalf("borrow after panicking callback: %v", err)
	}
}
