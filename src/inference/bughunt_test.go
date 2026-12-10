package inference

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func bughuntRecv(t *testing.T, ch <-chan *Result, what string) *Result {
	t.Helper()
	select {
	case res := <-ch:
		return res
	case <-time.After(3 * time.Second):
		t.Fatalf("timeout waiting result for %s", what)
		return nil
	}
}

// Bug hunt C02: request kedaluwarsa yang dibuang FairQueue.Pop harus
// melepaskan accounting admission + reservasi kuota dan memberi tahu
// waiter duplikat idempotensi, bukan menggantung/duplikat menghilang.
func TestBughuntExpiredDropReleasesAccountingAndNotifiesDup(t *testing.T) {
	gate := make(chan struct{})
	started := make(chan struct{}, 1)
	var calls atomic.Int32
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 16}, func(_ context.Context, in any) (any, error) {
		if calls.Add(1) == 1 {
			select {
			case started <- struct{}{}:
			default:
			}
			<-gate
		}
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	ch1, err := s.SubmitRequest(context.Background(), "one", RequestMeta{Tenant: "tenant-a"})
	if err != nil {
		t.Fatal(err)
	}
	<-started

	meta2 := RequestMeta{Tenant: "tenant-a", IdempotencyKey: "k2", Deadline: time.Now().Add(80 * time.Millisecond)}
	meta2.Cost.TotalTokens = 10
	meta2.Cost.KVBytes = 100
	meta2.Cost.MemoryBytes = 100
	ch2, err := s.SubmitRequest(context.Background(), "two", meta2)
	if err != nil {
		t.Fatal(err)
	}
	meta3 := RequestMeta{Tenant: "tenant-a", IdempotencyKey: "k2", Deadline: time.Now().Add(30 * time.Second)}
	ch3, err := s.SubmitRequest(context.Background(), "two-dup", meta3)
	if err != nil {
		t.Fatal(err)
	}

	time.Sleep(150 * time.Millisecond) // lewati deadline req2 selagi antre
	close(gate)

	if res := bughuntRecv(t, ch1, "req1"); res.Err != nil {
		t.Fatalf("req1 err=%v", res.Err)
	}
	res2 := bughuntRecv(t, ch2, "req2 expired")
	if res2.Err == nil {
		t.Fatalf("req2 harus deadline error, got %+v", res2)
	}
	res3 := bughuntRecv(t, ch3, "req3 dup waiter")
	if res3.Err == nil {
		t.Fatalf("dup waiter harus menerima deadline error, got %+v", res3)
	}

	s.mu.Lock()
	queued, kv, mem := s.adm.queuedTokens, s.adm.reservedKV, s.adm.reservedMem
	s.mu.Unlock()
	if queued != 0 || kv != 0 || mem != 0 {
		t.Fatalf("admission accounting leaked after expired drop: queued=%d kv=%d mem=%d", queued, kv, mem)
	}
}

// Bug hunt C05: drain-on-Stop BatchSession tidak boleh meninggalkan
// hasil batch secara acak karena select dengan channel stopping yang
// sudah tertutup.
func TestBughuntBatchStopDrainDeliversAll(t *testing.T) {
	sess, err := NewBatchSession(BatchConfig{
		MaxBatchSize: 32,
		MaxWaitTime:  time.Hour,
		MaxPending:   64,
	}, func(_ context.Context, reqs []BatchRequest) (BatchResult, error) {
		res := BatchResult{}
		for _, r := range reqs {
			res.IDs = append(res.IDs, r.ID)
			res.Data = append(res.Data, r.Input)
			res.Errs = append(res.Errs, nil)
		}
		return res, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := sess.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer sess.Close()

	chs := make([]<-chan *Result, 0, 8)
	for i := 0; i < 8; i++ {
		ch, err := sess.Submit(context.Background(), i)
		if err != nil {
			t.Fatal(err)
		}
		chs = append(chs, ch)
	}
	// Beri worker waktu mengumpulkan batch (timer 1 jam tidak menembak).
	time.Sleep(100 * time.Millisecond)
	if err := sess.Stop(); err != nil {
		t.Fatal(err)
	}
	for i, ch := range chs {
		res := bughuntRecv(t, ch, fmt.Sprintf("batch req %d", i))
		if res.Err != nil || res.Data.(int) != i {
			t.Fatalf("batch req %d res=%+v", i, res)
		}
	}
}

// Bug hunt C06: pekerjaan yang sudah terantre di Session tidak boleh
// hilang senyap saat Stop menutup worker; pemanggil harus menerima
// hasil (drain) bukan menggantung.
func TestBughuntSessionStopDrainsQueuedWork(t *testing.T) {
	gate := make(chan struct{})
	started := make(chan struct{}, 1)
	var calls atomic.Int32
	sess, err := NewSession(1, 4, func(_ context.Context, in any) (any, error) {
		if calls.Add(1) == 1 {
			select {
			case started <- struct{}{}:
			default:
			}
			<-gate
		}
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := sess.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer sess.Close()

	ch1, err := sess.Submit(context.Background(), "one")
	if err != nil {
		t.Fatal(err)
	}
	<-started
	ch2, err := sess.Submit(context.Background(), "two")
	if err != nil {
		t.Fatal(err)
	}

	stopDone := make(chan error, 1)
	go func() { stopDone <- sess.Stop() }()
	time.Sleep(50 * time.Millisecond) // stopping tertutup selagi infer pertama jalan
	close(gate)
	if err := <-stopDone; err != nil {
		t.Fatal(err)
	}
	if res := bughuntRecv(t, ch1, "session req1"); res.Err != nil || res.Data.(string) != "one" {
		t.Fatalf("req1 res=%+v", res)
	}
	if res := bughuntRecv(t, ch2, "session req2 queued"); res.Err != nil || res.Data.(string) != "two" {
		t.Fatalf("req2 res=%+v", res)
	}
}

// Bug hunt C09: cache completed idempotensi scheduler tidak boleh
// tumbuh tanpa batas; entri tertua tereviktasi setelah batas.
func TestBughuntCompletedIdempotencyCacheBounded(t *testing.T) {
	var calls atomic.Int32
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 8}, func(_ context.Context, in any) (any, error) {
		calls.Add(1)
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	for i := 0; i < 1100; i++ {
		meta := RequestMeta{Tenant: "tenant-a", IdempotencyKey: fmt.Sprintf("k%d", i)}
		ch, err := s.SubmitRequest(context.Background(), i, meta)
		if err != nil {
			t.Fatal(err)
		}
		if res := <-ch; res.Err != nil {
			t.Fatalf("submit %d: %v", i, res.Err)
		}
	}
	before := calls.Load()
	ch, err := s.SubmitRequest(context.Background(), "again", RequestMeta{Tenant: "tenant-a", IdempotencyKey: "k0"})
	if err != nil {
		t.Fatal(err)
	}
	if res := <-ch; res.Err != nil {
		t.Fatal(res.Err)
	}
	if calls.Load() <= before {
		t.Fatal("k0 replayed from unbounded completed cache; oldest entry should have been evicted")
	}
}

type bughuntTrackedModel struct {
	releaseEntered chan struct{}
	releaseGate    chan struct{}
	enterOnce      sync.Once
	released       atomic.Bool
}

func (m *bughuntTrackedModel) Descriptor() *ModelDescriptor { return &ModelDescriptor{} }
func (m *bughuntTrackedModel) Manifest() *ModelManifest     { return &ModelManifest{} }
func (m *bughuntTrackedModel) Tokenizer() data.Tokenizer    { return nil }
func (m *bughuntTrackedModel) AcquireSession() error        { return nil }
func (m *bughuntTrackedModel) TrimIdleCache()               {}
func (m *bughuntTrackedModel) Close(context.Context) error  { return nil }
func (m *bughuntTrackedModel) Forward(context.Context, []int64, any) (any, any, error) {
	return nil, nil, nil
}
func (m *bughuntTrackedModel) ReleaseSession() error {
	m.enterOnce.Do(func() { close(m.releaseEntered) })
	<-m.releaseGate
	m.released.Store(true)
	return nil
}

// Bug hunt C11: Close kedua tidak boleh kembali sebelum
// ReleaseSession selesai pada Close pertama.
func TestBughuntModelSessionCloseWaitsForRelease(t *testing.T) {
	fake := &bughuntTrackedModel{
		releaseEntered: make(chan struct{}),
		releaseGate:    make(chan struct{}),
	}
	sess, err := NewModelSession(fake, 4)
	if err != nil {
		t.Fatal(err)
	}
	first := make(chan error, 1)
	go func() { first <- sess.Close() }()
	<-fake.releaseEntered

	second := make(chan error, 1)
	go func() { second <- sess.Close() }()
	select {
	case err := <-second:
		t.Fatalf("second Close returned (%v) before ReleaseSession completed", err)
	case <-time.After(300 * time.Millisecond):
	}
	close(fake.releaseGate)
	if err := <-first; err != nil {
		t.Fatal(err)
	}
	if err := <-second; err != nil {
		t.Fatal(err)
	}
	if !fake.released.Load() {
		t.Fatal("model session was not released")
	}
}

type bughuntFakeSource struct{}

func (bughuntFakeSource) Name() string      { return "t0" }
func (bughuntFakeSource) Shape() []int64    { return []int64{4} }
func (bughuntFakeSource) DType() string     { return "F64" }
func (bughuntFakeSource) QuantType() string { return "none" }
func (bughuntFakeSource) Materialize(context.Context) (*tensor.Tensor, error) {
	return tensor.From([]float64{1, 2, 3, 4}, 4)
}

// Bug hunt C03: dua transisi Release-to-idle yang tumpang-tindih untuk
// tensor sama tidak boleh double-count idleBytes, menduplikasi urutan
// idle, atau membocorkan reservasi pertama. Skenario deterministik
// memakai antrean FIFO budget: releaser pertama terblokir di Reserve,
// di-revive dan dirilis lagi oleh releaser kedua yang antre di
// belakangnya, lalu reservasi eksternal dilepas berurutan.
func TestBughuntGGUFCacheDoubleReleaseTransition(t *testing.T) {
	ctx := context.Background()
	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{CacheBytes: 64},
		Policy: memory.PressureQueue,
	})
	if err != nil {
		t.Fatal(err)
	}
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{
		MaxIdleBytes: 1 << 20,
		Budget:       budget,
	})
	if err != nil {
		t.Fatal(err)
	}
	src := bughuntFakeSource{}
	if _, err := cache.Acquire(ctx, src); err != nil {
		t.Fatal(err)
	}
	// Isi 48 dari 64 byte budget: reservasi idle 32 byte pertama
	// terblokir (48+32>64), kedua antre di belakangnya (FIFO).
	ext, err := budget.Reserve(ctx, memory.MemoryCache, 48)
	if err != nil {
		t.Fatal(err)
	}

	releaseA := make(chan error, 1)
	go func() { releaseA <- cache.Release("t0") }()
	time.Sleep(100 * time.Millisecond) // A kini antre di Reserve (FIFO)

	// Revive lalu release lagi: transisi kedua antre di belakang A.
	if _, err := cache.Acquire(ctx, src); err != nil {
		t.Fatal(err)
	}
	releaseB := make(chan error, 1)
	go func() { releaseB <- cache.Release("t0") }()
	time.Sleep(100 * time.Millisecond)

	if err := ext.Release(); err != nil {
		t.Fatal(err)
	}
	if err := <-releaseA; err != nil {
		t.Fatal(err)
	}
	if err := <-releaseB; err != nil {
		t.Fatal(err)
	}

	cache.mu.Lock()
	idleBytes := cache.idleBytes
	orderCount := 0
	for _, name := range cache.idleOrder {
		if name == "t0" {
			orderCount++
		}
	}
	cache.mu.Unlock()
	if idleBytes != 32 {
		t.Fatalf("idleBytes=%d, want 32 (double-counted transition)", idleBytes)
	}
	if orderCount != 1 {
		t.Fatalf("idleOrder contains t0 %d times, want 1", orderCount)
	}
	if usage := budget.Stats().Usage.CacheBytes; usage != 32 {
		t.Fatalf("budget cache usage=%d, want 32 (one reservation leaked)", usage)
	}
}
