package inference

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// RuntimeState adalah status lifecycle model runtime.
type RuntimeState int

const (
	RuntimeStateNew RuntimeState = iota
	RuntimeStateLoading
	RuntimeStateValidating
	RuntimeStatePreparing
	RuntimeStateWarmingUp
	RuntimeStateReady
	RuntimeStateDraining
	RuntimeStateFailed
	RuntimeStateClosed
)

func (s RuntimeState) String() string {
	names := [...]string{"new", "loading", "validating", "preparing", "warming_up", "ready", "draining", "failed", "closed"}
	if int(s) >= 0 && int(s) < len(names) {
		return names[s]
	}
	return fmt.Sprintf("unknown(%d)", int(s))
}

// ModelIdentity mengidentifikasi model dan revisi yang dimuat.
type ModelIdentity struct {
	ModelID  string
	Version  string
	Revision string
}

func (id ModelIdentity) Validate() error {
	if id.ModelID == "" || id.Version == "" {
		return fmt.Errorf("%w: model identity requires model_id and version", errs.ErrInvalidArgument)
	}
	return nil
}

// CapabilitySnapshot adalah snapshot kapabilitas runtime/model yang dapat diinspeksi.
type CapabilitySnapshot struct {
	Backend           string
	DType             string
	SupportsBatch     bool
	SupportsStreaming bool
	MaxBatchSize      int
	MaxSequenceLength int
}

// ModelLimits mendefinisikan batas resource runtime.
type ModelLimits struct {
	MaxInFlight          int
	MaxQueue             int
	MemoryLimitBytes     int64
	WorkspaceBytesPerRun int64
}

func (l ModelLimits) Validate() error {
	if l.MaxInFlight < 1 {
		return fmt.Errorf("%w: MaxInFlight must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxQueue < 0 {
		return fmt.Errorf("%w: MaxQueue must not be negative", errs.ErrInvalidArgument)
	}
	if l.MemoryLimitBytes < 0 || l.WorkspaceBytesPerRun < 0 {
		return fmt.Errorf("%w: memory/workspace limits must not be negative", errs.ErrInvalidArgument)
	}
	if l.MemoryLimitBytes > 0 && l.WorkspaceBytesPerRun > l.MemoryLimitBytes {
		return fmt.Errorf("%w: workspace per run exceeds memory limit", errs.ErrInvalidArgument)
	}
	return nil
}

// ModelBackend adalah kontrak backend/model yang dikelola runtime.
type ModelBackend interface {
	Validate(context.Context) error
	Prepare(context.Context) error
	Warmup(context.Context) error
	Infer(ctx context.Context, input any) (any, error)
	Close(context.Context) error
}

// ModelRuntimeStats menyimpan statistik runtime model.
type ModelRuntimeStats struct {
	Submitted   int64
	Completed   int64
	Failed      int64
	Rejected    int64
	InFlight    int64
	Queued      int64
	ReservedWS  int64
	QueueWaitNS int64
	RunNS       int64
	LoadNS      int64
	LastRunNS   int64
}

// ModelRuntime mengelola lifecycle model dan eksekusi inferensi terbatas.
type ModelRuntime struct {
	mu            sync.Mutex
	cond          *sync.Cond
	state         RuntimeState
	identity      ModelIdentity
	caps          CapabilitySnapshot
	limits        ModelLimits
	backend       ModelBackend
	stats         ModelRuntimeStats
	runSlots      chan struct{}
	drainCh       chan struct{}
	inflightCount int64
	inflightZero  chan struct{}
	loadErr       error
	// backendClosed menandai backend sudah ditutup tepat sekali
	// oleh jalur mana pun (load gagal atau Close) agar Close
	// berikutnya tidak memanggil backend.Close kedua kali (D3-6).
	backendClosed bool
}

// closeBackendOnce menutup backend tepat sekali sepanjang
// lifecycle runtime. Pemanggil tidak boleh memegang rt.mu.
func (rt *ModelRuntime) closeBackendOnce(ctx context.Context) error {
	rt.mu.Lock()
	if rt.backendClosed {
		rt.mu.Unlock()
		return nil
	}
	rt.backendClosed = true
	backend := rt.backend
	rt.mu.Unlock()
	if backend == nil {
		return nil
	}
	return backend.Close(ctx)
}

// NewModelRuntime membuat runtime model dalam status New.
func NewModelRuntime(identity ModelIdentity, caps CapabilitySnapshot, limits ModelLimits, backend ModelBackend) (*ModelRuntime, error) {
	if err := identity.Validate(); err != nil {
		return nil, err
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if backend == nil {
		return nil, fmt.Errorf("%w: model backend is required", errs.ErrInvalidArgument)
	}
	rt := &ModelRuntime{state: RuntimeStateNew, identity: identity, caps: caps, limits: limits, backend: backend,
		runSlots: make(chan struct{}, limits.MaxInFlight), drainCh: make(chan struct{})}
	rt.inflightZero = make(chan struct{})
	close(rt.inflightZero)
	rt.cond = sync.NewCond(&rt.mu)
	return rt, nil
}

// inflightIncLocked mencatat satu panggilan berjalan; dipanggil dengan
// rt.mu terpegang. Channel zero dibuat ulang pada transisi 0->1.
func (rt *ModelRuntime) inflightIncLocked() {
	if rt.inflightCount == 0 {
		rt.inflightZero = make(chan struct{})
	}
	rt.inflightCount++
}

// inflightDecLocked melepas satu panggilan berjalan; mencapai nol
// menutup channel zero yang ditangkap Drain/Close.
func (rt *ModelRuntime) inflightDecLocked() {
	rt.inflightCount--
	if rt.inflightCount == 0 {
		close(rt.inflightZero)
	}
}

func (rt *ModelRuntime) setStateLocked(state RuntimeState) { rt.state = state; rt.cond.Broadcast() }
func (rt *ModelRuntime) State() RuntimeState               { rt.mu.Lock(); defer rt.mu.Unlock(); return rt.state }
func (rt *ModelRuntime) Identity() ModelIdentity           { return rt.identity }
func (rt *ModelRuntime) Capabilities() CapabilitySnapshot  { return rt.caps }
func (rt *ModelRuntime) Stats() ModelRuntimeStats {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.stats
}

// Snapshot mengembalikan identitas, state, kapabilitas, dan stats.
type RuntimeSnapshot struct {
	Identity     ModelIdentity
	State        RuntimeState
	Capabilities CapabilitySnapshot
	Stats        ModelRuntimeStats
}

func (rt *ModelRuntime) Snapshot() RuntimeSnapshot {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return RuntimeSnapshot{Identity: rt.identity, State: rt.state, Capabilities: rt.caps, Stats: rt.stats}
}

// Load menjalankan transisi load->validate->prepare->warmup->ready. Hanya dari New.
func (rt *ModelRuntime) Load(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	rt.mu.Lock()
	if rt.state != RuntimeStateNew {
		state := rt.state
		rt.mu.Unlock()
		return fmt.Errorf("%w: cannot load from %s", errs.ErrInvalidState, state)
	}
	rt.setStateLocked(RuntimeStateLoading)
	rt.mu.Unlock()
	fail := func(stage string, err error) error {
		rt.mu.Lock()
		rt.state = RuntimeStateFailed
		rt.loadErr = fmt.Errorf("%s: %w", stage, err)
		rt.cond.Broadcast()
		rt.mu.Unlock()
		_ = rt.closeBackendOnce(context.Background())
		return rt.loadErr
	}
	steps := []struct {
		name  string
		state RuntimeState
		fn    func(context.Context) error
	}{
		{"validate", RuntimeStateValidating, rt.backend.Validate},
		{"prepare", RuntimeStatePreparing, rt.backend.Prepare},
		{"warmup", RuntimeStateWarmingUp, rt.backend.Warmup},
	}
	for _, step := range steps {
		if err := ctx.Err(); err != nil {
			return fail(step.name, err)
		}
		rt.mu.Lock()
		rt.setStateLocked(step.state)
		rt.mu.Unlock()
		if err := step.fn(ctx); err != nil {
			return fail(step.name, err)
		}
	}
	rt.mu.Lock()
	rt.setStateLocked(RuntimeStateReady)
	rt.mu.Unlock()
	return nil
}

func (rt *ModelRuntime) reserveSlot(ctx context.Context) error {
	select {
	case rt.runSlots <- struct{}{}:
		return nil
	default:
	}
	rt.mu.Lock()
	if rt.state != RuntimeStateReady {
		state := rt.state
		rt.stats.Rejected++
		rt.mu.Unlock()
		return fmt.Errorf("%w: runtime is not ready (%s)", errs.ErrInvalidState, state)
	}
	if rt.stats.Queued >= int64(rt.limits.MaxQueue) {
		rt.stats.Rejected++
		rt.mu.Unlock()
		return fmt.Errorf("%w: model runtime queue is full", errs.ErrResourceExhausted)
	}
	rt.stats.Queued++
	drainCh := rt.drainCh
	rt.mu.Unlock()
	select {
	case rt.runSlots <- struct{}{}:
		rt.mu.Lock()
		rt.stats.Queued--
		rt.mu.Unlock()
		return nil
	case <-drainCh:
		rt.mu.Lock()
		rt.stats.Queued--
		rt.stats.Rejected++
		rt.mu.Unlock()
		return fmt.Errorf("%w: runtime is draining", errs.ErrInvalidState)
	case <-ctx.Done():
		rt.mu.Lock()
		rt.stats.Queued--
		rt.mu.Unlock()
		return ctx.Err()
	}
}

// Run menjalankan inferensi dengan batas queue/in-flight, context, dan reservasi workspace.
func (rt *ModelRuntime) Run(ctx context.Context, input any) (any, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	queueStart := time.Now()
	if err := rt.reserveSlot(ctx); err != nil {
		return nil, err
	}
	queueWait := time.Since(queueStart)
	defer func() { <-rt.runSlots }()
	rt.mu.Lock()
	if rt.state != RuntimeStateReady {
		state := rt.state
		rt.stats.Rejected++
		rt.mu.Unlock()
		return nil, fmt.Errorf("%w: runtime is not ready (%s)", errs.ErrInvalidState, state)
	}
	if rt.limits.MemoryLimitBytes > 0 && rt.stats.ReservedWS+rt.limits.WorkspaceBytesPerRun > rt.limits.MemoryLimitBytes {
		rt.stats.Rejected++
		rt.mu.Unlock()
		return nil, fmt.Errorf("%w: workspace reservation exceeds memory limit", errs.ErrResourceExhausted)
	}
	rt.stats.Submitted++
	rt.stats.InFlight++
	rt.stats.QueueWaitNS += queueWait.Nanoseconds()
	rt.stats.ReservedWS += rt.limits.WorkspaceBytesPerRun
	rt.inflightIncLocked()
	rt.mu.Unlock()
	defer func() {
		rt.mu.Lock()
		rt.stats.InFlight--
		rt.stats.ReservedWS -= rt.limits.WorkspaceBytesPerRun
		rt.inflightDecLocked()
		rt.cond.Broadcast()
		rt.mu.Unlock()
	}()
	if err := ctx.Err(); err != nil {
		rt.mu.Lock()
		rt.stats.Failed++
		rt.mu.Unlock()
		return nil, err
	}
	runStart := time.Now()
	out, err := rt.backend.Infer(ctx, input)
	runDur := time.Since(runStart)
	rt.mu.Lock()
	rt.stats.LastRunNS = runDur.Nanoseconds()
	rt.stats.RunNS += rt.stats.LastRunNS
	if err != nil {
		rt.stats.Failed++
	} else {
		rt.stats.Completed++
	}
	rt.mu.Unlock()
	return out, err
}

func (rt *ModelRuntime) beginDrainLocked() {
	if rt.state == RuntimeStateDraining {
		return
	}
	rt.setStateLocked(RuntimeStateDraining)
	close(rt.drainCh)
}

// Drain menolak request baru dan menunggu in-flight selesai.
func (rt *ModelRuntime) Drain(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	rt.mu.Lock()
	switch rt.state {
	case RuntimeStateReady:
		rt.beginDrainLocked()
	case RuntimeStateDraining:
	default:
		state := rt.state
		rt.mu.Unlock()
		return fmt.Errorf("%w: cannot drain from %s", errs.ErrInvalidState, state)
	}
	zeroCh := rt.inflightZero
	rt.mu.Unlock()
	select {
	case <-zeroCh:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Close menutup runtime. Jika Ready, masuk Draining lalu menunggu in-flight selesai.
func (rt *ModelRuntime) Close(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	rt.mu.Lock()
	if rt.state == RuntimeStateClosed {
		rt.mu.Unlock()
		return nil
	}
	if rt.state == RuntimeStateNew {
		rt.state = RuntimeStateClosed
		rt.cond.Broadcast()
		rt.mu.Unlock()
		return rt.closeBackendOnce(ctx)
	}
	if rt.state == RuntimeStateReady {
		rt.beginDrainLocked()
	}
	if rt.state != RuntimeStateDraining && rt.state != RuntimeStateFailed {
		state := rt.state
		rt.mu.Unlock()
		return fmt.Errorf("%w: cannot close from %s", errs.ErrInvalidState, state)
	}
	zeroCh := rt.inflightZero
	rt.mu.Unlock()
	select {
	case <-zeroCh:
	case <-ctx.Done():
		return ctx.Err()
	}
	rt.mu.Lock()
	if rt.state == RuntimeStateClosed {
		rt.mu.Unlock()
		return nil
	}
	rt.state = RuntimeStateClosed
	rt.cond.Broadcast()
	rt.mu.Unlock()
	return rt.closeBackendOnce(ctx)
}

// Unload adalah alias Close untuk semantik lifecycle model.
func (rt *ModelRuntime) Unload(ctx context.Context) error { return rt.Close(ctx) }
