package compute

import (
	"context"
	"math"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// callbackRegisterBackend memanggil Register dari dalam Supports — bentuk
// callback yang deadlock pada disiplin lock lama (RLock saat Select).
type callbackRegisterBackend struct {
	reg  *Registry
	once atomic.Bool
	done atomic.Bool
}

func (b *callbackRegisterBackend) Name() string      { return "callback-register" }
func (b *callbackRegisterBackend) Kind() BackendKind { return BackendReference }
func (b *callbackRegisterBackend) Execute(context.Context, KernelSpec, Invocation) error {
	return nil
}
func (b *callbackRegisterBackend) Supports(KernelSpec, Invocation) bool {
	if b.once.CompareAndSwap(false, true) {
		_ = b.reg.Register(noopCallbackBackend{})
		b.done.Store(true)
	}
	return true
}

type noopCallbackBackend struct{}

func (noopCallbackBackend) Name() string      { return "noop-callback" }
func (noopCallbackBackend) Kind() BackendKind { return BackendReference }
func (noopCallbackBackend) Supports(KernelSpec, Invocation) bool {
	return false
}
func (noopCallbackBackend) Execute(context.Context, KernelSpec, Invocation) error {
	return nil
}

// Bug hunt CP-4a (compute): Supports yang memanggil balik registry
// (Register) tidak boleh deadlock.
func TestBughuntRegistrySupportsCallbackNoDeadlock(t *testing.T) {
	reg := NewRegistry()
	cb := &callbackRegisterBackend{reg: reg}
	if err := reg.Register(cb); err != nil {
		t.Fatal(err)
	}
	defer reg.Close()
	a := floatArg(t, []float64{1}, 1)
	out := outputArg(t, 1)
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	done := make(chan error, 1)
	go func() {
		_, err := reg.Select(spec, Invocation{Inputs: []Argument{a, a}, Outputs: []Argument{out}})
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Select with callback backend: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatalf("Select deadlocked on backend Supports callback into registry")
	}
	if !cb.done.Load() {
		t.Fatalf("Supports callback into Register did not run")
	}
}

// blockingBackend menahan Execute sampai release ditutup dan mencatat
// apakah Close terpanggil lebih dulu.
type blockingBackend struct {
	entered chan struct{}
	release chan struct{}
	closed  atomic.Bool
}

func (b *blockingBackend) Name() string      { return "blocking" }
func (b *blockingBackend) Kind() BackendKind { return BackendReference }
func (b *blockingBackend) Supports(KernelSpec, Invocation) bool {
	return true
}
func (b *blockingBackend) Execute(ctx context.Context, _ KernelSpec, _ Invocation) error {
	close(b.entered)
	select {
	case <-b.release:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
func (b *blockingBackend) Close() error {
	b.closed.Store(true)
	return nil
}

// Bug hunt CP-4b (compute): Close harus menunggu Execute registry yang
// sedang berjalan selesai sebelum menutup backend (tidak ada
// use-after-close pada backend yang baru saja dipilih).
func TestBughuntRegistryCloseDrainsInflight(t *testing.T) {
	reg := NewRegistry()
	backend := &blockingBackend{entered: make(chan struct{}), release: make(chan struct{})}
	if err := reg.Register(backend); err != nil {
		t.Fatal(err)
	}
	a := floatArg(t, []float64{1}, 1)
	out := outputArg(t, 1)
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, a}, Outputs: []Argument{out}}

	execDone := make(chan error, 1)
	go func() { execDone <- reg.Execute(context.Background(), spec, call) }()
	<-backend.entered

	closeDone := make(chan error, 1)
	go func() { closeDone <- reg.Close() }()

	select {
	case <-closeDone:
		t.Fatalf("Close returned while Execute still in flight (backend closed early=%v)", backend.closed.Load())
	case <-time.After(300 * time.Millisecond):
	}
	if backend.closed.Load() {
		t.Fatalf("backend Close called while its Execute was still running")
	}

	close(backend.release)
	if err := <-execDone; err != nil {
		t.Fatalf("Execute: %v", err)
	}
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatalf("Close did not finish after in-flight Execute drained")
	}
	if !backend.closed.Load() {
		t.Fatalf("backend Close never called after drain")
	}
	// Dispatch setelah Close ditolak.
	if err := reg.Execute(context.Background(), spec, call); err == nil {
		t.Fatalf("Execute after Close must fail")
	}
}

// Bug hunt B3 (compute): convOutSize dengan kernel raksasa dan
// dilation harus menolak (0 = tidak muat), bukan overflow ke bentuk
// positif palsu.
func TestBughuntConvOutSizeOverflow(t *testing.T) {
	if got := convOutSize(10, math.MaxInt64, 1, 0, 2); got != 0 {
		t.Fatalf("convOutSize overflow got %d, want 0", got)
	}
	if got := convOutSize(10, 3, 1, math.MaxInt64, 1); got != 0 {
		t.Fatalf("convOutSize padding overflow got %d, want 0", got)
	}
}

// Bug hunt CP-1 (compute): grouped conv dengan outChannels % groups != 0
// harus ditolak validasi, bukan panic divide-by-zero / OOB di execution
// (outPerGroup = OC/groups menjadi 0 atau icBase melampaui input channels).
func TestBughuntConvGroupedOutChannels(t *testing.T) {
	params := convParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 3}
	if _, ok := convOutputDims([]int64{1, 3, 2, 2}, []int64{2, 1, 2, 2}, params); ok {
		t.Fatalf("grouped conv out=2 groups=3 must be rejected")
	}
	params2 := convParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 2}
	if _, ok := convOutputDims([]int64{1, 4, 2, 2}, []int64{3, 2, 2, 2}, params2); ok {
		t.Fatalf("grouped conv out=3 groups=2 must be rejected")
	}
	// Kelompok valid tetap diterima.
	params3 := convParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 2}
	if _, ok := convOutputDims([]int64{1, 4, 2, 2}, []int64{4, 2, 2, 2}, params3); !ok {
		t.Fatalf("valid grouped conv must be accepted")
	}
}

// Bug hunt CP-5 (compute): transpose/reshape in-place yang storage
// output-nya beralias storage input (handle sama maupun handle
// retain-saudara atas alokasi yang sama) harus ditolak eksplisit, bukan
// menghasilkan korup senyap ([[1,3],[3,4]] alih-alih [[1,3],[2,4]]).
func TestBughuntShapeInPlaceAliasingRejected(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	in := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)

	transposeSpec := KernelSpec{Operation: OpTranspose, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{1, 0}}
	sameHandle := Argument{Metadata: in.Metadata, Storage: in.Storage}
	if err := Run(ctx, backend, transposeSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{sameHandle}}); err == nil {
		t.Fatalf("in-place transpose (same handle) must be rejected")
	}

	sibling, err := in.Storage.Retain()
	if err != nil {
		t.Fatal(err)
	}
	defer sibling.Release()
	siblingOut := Argument{Metadata: in.Metadata, Storage: sibling}
	if err := Run(ctx, backend, transposeSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{siblingOut}}); err == nil {
		t.Fatalf("in-place transpose (retain sibling) must be rejected")
	}

	reshapeSpec := KernelSpec{Operation: OpReshape, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, reshapeSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{sameHandle}}); err == nil {
		t.Fatalf("in-place reshape (same handle) must be rejected")
	}

	// Non-aliased tetap berfungsi.
	out := outputArg(t, 2, 2)
	if err := Run(ctx, backend, transposeSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("non-aliased transpose rejected: %v", err)
	}
	assertExact(t, "transpose non-aliased", readFixture(t, out, 4), []float64{1, 3, 2, 4})
}

// Bug hunt CP-6 (compute): perkalian channel wDims[1]*groups yang overflow
// int64 dan wrap ke nilai yang cocok secara semu (0) harus ditolak.
func TestBughuntConvChannelOverflow(t *testing.T) {
	params := convParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 4}
	if _, ok := convOutputDims([]int64{1, 0, 3, 3}, []int64{2, 4611686018427387904, 0, 3}, params); ok {
		t.Fatalf("overflowing channel product must be rejected")
	}
}
