package inference

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

type fakeBackend struct {
	validateErr error
	prepareErr  error
	warmupErr   error
	inferFn     func(context.Context, any) (any, error)
	closeN      atomic.Int32
	mu          sync.Mutex
	closed      bool
}

func (f *fakeBackend) Validate(context.Context) error { return f.validateErr }
func (f *fakeBackend) Prepare(context.Context) error  { return f.prepareErr }
func (f *fakeBackend) Warmup(context.Context) error   { return f.warmupErr }
func (f *fakeBackend) Infer(ctx context.Context, in any) (any, error) {
	if f.inferFn != nil {
		return f.inferFn(ctx, in)
	}
	return in, nil
}
func (f *fakeBackend) Close(context.Context) error {
	f.closeN.Add(1)
	f.mu.Lock()
	f.closed = true
	f.mu.Unlock()
	return nil
}

func testIdentity() ModelIdentity {
	return ModelIdentity{ModelID: "m1", Version: "v1", Revision: "r1"}
}
func testCaps() CapabilitySnapshot { return CapabilitySnapshot{Backend: "cpu", DType: "float32"} }
func testLimits() ModelLimits {
	return ModelLimits{MaxInFlight: 2, MaxQueue: 2, MemoryLimitBytes: 1024, WorkspaceBytesPerRun: 128}
}

func TestModelRuntimeLifecycleLoadRunDrainClose(t *testing.T) {
	be := &fakeBackend{}
	rt, err := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if rt.State() != RuntimeStateNew {
		t.Fatalf("state=%s want new", rt.State())
	}
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	if rt.State() != RuntimeStateReady {
		t.Fatalf("state=%s want ready", rt.State())
	}
	out, err := rt.Run(context.Background(), 7)
	if err != nil || out.(int) != 7 {
		t.Fatalf("Run=%v err=%v", out, err)
	}
	if err := rt.Drain(context.Background()); err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if rt.State() != RuntimeStateDraining {
		t.Fatalf("state=%s want draining", rt.State())
	}
	if err := rt.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if rt.State() != RuntimeStateClosed {
		t.Fatalf("state=%s want closed", rt.State())
	}
	if be.closeN.Load() != 1 {
		t.Fatalf("closeN=%d want 1", be.closeN.Load())
	}
	if err := rt.Close(context.Background()); err != nil {
		t.Fatalf("Close2: %v", err)
	}
}

func TestModelRuntimeRejectsWhenNotReadyOrDraining(t *testing.T) {
	be := &fakeBackend{}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	if _, err := rt.Run(context.Background(), 1); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("expected invalid state, got %v", err)
	}
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := rt.Drain(context.Background()); err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if _, err := rt.Run(context.Background(), 1); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("expected invalid state after drain, got %v", err)
	}
}

func TestModelRuntimeCancellationAndBoundedQueue(t *testing.T) {
	block := make(chan struct{})
	be := &fakeBackend{inferFn: func(ctx context.Context, in any) (any, error) {
		select {
		case <-block:
			return in, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}
	limits := ModelLimits{MaxInFlight: 1, MaxQueue: 1, MemoryLimitBytes: 1024, WorkspaceBytesPerRun: 1}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), limits, be)
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}

	done1 := make(chan error, 1)
	go func() { _, err := rt.Run(context.Background(), "a"); done1 <- err }()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().InFlight != 1 {
		time.Sleep(5 * time.Millisecond)
	}
	if rt.Stats().InFlight != 1 {
		t.Fatal("request 1 did not become in-flight")
	}

	// request kedua masuk antrean (menunggu slot).
	ctx2, cancel2 := context.WithCancel(context.Background())
	done2 := make(chan error, 1)
	go func() { _, err := rt.Run(ctx2, "b"); done2 <- err }()
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().Queued != 1 {
		time.Sleep(5 * time.Millisecond)
	}
	if rt.Stats().Queued != 1 {
		t.Fatal("request 2 did not enter queue")
	}

	// antrean penuh -> ditolak.
	_, err := rt.Run(context.Background(), "c")
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected resource exhausted, got %v", err)
	}

	// batalkan request yang sedang antre.
	cancel2()
	if err := <-done2; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected canceled, got %v", err)
	}

	close(block)
	if err := <-done1; err != nil {
		t.Fatalf("done1: %v", err)
	}
	_ = rt.Close(context.Background())
}

func TestModelRuntimeWorkspaceLimit(t *testing.T) {
	be := &fakeBackend{}
	limits := ModelLimits{MaxInFlight: 2, MaxQueue: 0, MemoryLimitBytes: 100, WorkspaceBytesPerRun: 80}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), limits, be)
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	block := make(chan struct{})
	be.inferFn = func(ctx context.Context, in any) (any, error) {
		select {
		case <-block:
			return in, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	done := make(chan struct{})
	go func() { _, _ = rt.Run(context.Background(), 1); close(done) }()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().InFlight == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	_, err := rt.Run(context.Background(), 2)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected resource exhausted, got %v", err)
	}
	close(block)
	<-done
	_ = rt.Close(context.Background())
}

func TestModelRuntimeSnapshotAndIdentity(t *testing.T) {
	be := &fakeBackend{}
	id := testIdentity()
	caps := CapabilitySnapshot{Backend: "cpu", DType: "float16", SupportsBatch: true, MaxBatchSize: 8}
	rt, _ := NewModelRuntime(id, caps, testLimits(), be)
	snap := rt.Snapshot()
	if snap.Identity != id || snap.State != RuntimeStateNew || snap.Capabilities.Backend != "cpu" {
		t.Fatalf("unexpected snapshot: %+v", snap)
	}
}

func TestModelRuntimeLoadFailureMovesToFailed(t *testing.T) {
	want := errors.New("boom")
	be := &fakeBackend{prepareErr: want}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	err := rt.Load(context.Background())
	if err == nil || !errors.Is(err, want) {
		t.Fatalf("expected wrapped boom, got %v", err)
	}
	if rt.State() != RuntimeStateFailed {
		t.Fatalf("state=%s want failed", rt.State())
	}
	if be.closeN.Load() != 1 {
		t.Fatalf("backend should be closed on load failure")
	}
}

func TestModelRuntimeUnloadAlias(t *testing.T) {
	be := &fakeBackend{}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := rt.Unload(context.Background()); err != nil {
		t.Fatalf("Unload: %v", err)
	}
	if rt.State() != RuntimeStateClosed {
		t.Fatalf("state=%s want closed", rt.State())
	}
}

func TestModelRuntimeCloseWaitsInFlight(t *testing.T) {
	block := make(chan struct{})
	be := &fakeBackend{inferFn: func(ctx context.Context, in any) (any, error) { <-block; return in, nil }}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	_ = rt.Load(context.Background())
	doneRun := make(chan struct{})
	go func() { _, _ = rt.Run(context.Background(), 1); close(doneRun) }()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().InFlight == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	doneClose := make(chan error, 1)
	go func() { doneClose <- rt.Close(context.Background()) }()
	select {
	case err := <-doneClose:
		t.Fatalf("close returned early: %v", err)
	case <-time.After(50 * time.Millisecond):
		// expected: still waiting
	}
	close(block)
	if err := <-doneClose; err != nil {
		t.Fatalf("close err: %v", err)
	}
	<-doneRun
}

func TestModelRuntimeUnloadWaitsForActiveRequestThenSucceeds(t *testing.T) {
	block := make(chan struct{})
	be := &fakeBackend{inferFn: func(ctx context.Context, in any) (any, error) { <-block; return in, nil }}
	rt, err := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	doneRun := make(chan struct{})
	go func() { _, _ = rt.Run(context.Background(), 1); close(doneRun) }()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().InFlight == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	if rt.Stats().InFlight == 0 {
		t.Fatal("request did not become active")
	}
	doneUnload := make(chan error, 1)
	go func() { doneUnload <- rt.Unload(context.Background()) }()
	select {
	case err := <-doneUnload:
		t.Fatalf("unload returned early while active: %v", err)
	case <-time.After(50 * time.Millisecond):
		// expected: unload waits until in-flight refs reach zero
	}
	close(block)
	if err := <-doneUnload; err != nil {
		t.Fatalf("unload err: %v", err)
	}
	<-doneRun
	if rt.State() != RuntimeStateClosed {
		t.Fatalf("state=%s want closed", rt.State())
	}
}
