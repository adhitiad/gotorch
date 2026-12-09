package inference

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func schedulerTenantCtx(t *testing.T, tenant string) context.Context {
	t.Helper()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	return ctx
}

func TestSchedulerIdempotencyNamespacedByTenant(t *testing.T) {
	var calls atomic.Int64
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 8, MaxWait: 50 * time.Millisecond}, func(_ context.Context, in any) (any, error) {
		calls.Add(1)
		return in, nil
	})
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	metaA := RequestMeta{Tenant: "tenant-a", IdempotencyKey: "same-key"}
	chA, err := s.SubmitRequest(context.Background(), "a", metaA)
	if err != nil {
		t.Fatalf("Submit A: %v", err)
	}
	resA := <-chA
	if resA.Err != nil || resA.Data.(string) != "a" {
		t.Fatalf("resA=%+v", resA)
	}

	metaB := RequestMeta{Tenant: "tenant-b", IdempotencyKey: "same-key"}
	chB, err := s.SubmitRequest(context.Background(), "b", metaB)
	if err != nil {
		t.Fatalf("Submit B: %v", err)
	}
	resB := <-chB
	if resB.Err != nil || resB.Data.(string) != "b" {
		t.Fatalf("tenant-b menerima hasil tenant-a: %+v", resB)
	}
	if calls.Load() != 2 {
		t.Fatalf("infer harus berjalan dua kali (satu per tenant), dapat %d", calls.Load())
	}

	// Tenant yang sama dengan kunci sama tetap deduplikat.
	chA2, err := s.SubmitRequest(context.Background(), "a-lagi", metaA)
	if err != nil {
		t.Fatalf("Submit A ulang: %v", err)
	}
	resA2 := <-chA2
	if resA2.Data.(string) != "a" || calls.Load() != 2 {
		t.Fatalf("replay tenant sama harus dedup: res=%+v calls=%d", resA2, calls.Load())
	}
}

func TestSchedulerQuotaEnforcedWhenConfigured(t *testing.T) {
	manager, err := quota.NewManager(quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 1},
	}}})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	block := make(chan struct{})
	started := make(chan struct{}, 1)
	s, err := NewRequestSchedulerWithAdmission(
		SchedulerConfig{Workers: 1, QueueSize: 4, MaxWait: 20 * time.Millisecond},
		AdmissionConfig{MaxQueue: 4, Quota: manager},
		func(ctx context.Context, in any) (any, error) {
			select {
			case started <- struct{}{}:
			default:
			}
			select {
			case <-block:
				return in, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		},
	)
	if err != nil {
		t.Fatalf("NewRequestSchedulerWithAdmission: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	ctxA := schedulerTenantCtx(t, "tenant-a")
	ch, err := s.SubmitRequest(ctxA, 1, RequestMeta{Tenant: "tenant-a"})
	if err != nil {
		t.Fatalf("Submit pertama: %v", err)
	}
	<-started

	if _, err := s.SubmitRequest(ctxA, 2, RequestMeta{Tenant: "tenant-a"}); !errors.Is(err, quota.ErrQuotaExceeded) && !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("Submit kedua err=%v, ingin kuota exceeded", err)
	}
	if _, err := s.SubmitRequest(context.Background(), 3, RequestMeta{Tenant: "tenant-a"}); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("Submit tanpa principal err=%v, ingin ErrUnauthenticated", err)
	}

	close(block)
	res := <-ch
	if res.Err != nil {
		t.Fatalf("request pertama gagal: %v", res.Err)
	}
	ch3, err := s.SubmitRequest(ctxA, 3, RequestMeta{Tenant: "tenant-a"})
	if err != nil {
		t.Fatalf("Submit sesudah selesai harus boleh: %v", err)
	}
	res3 := <-ch3
	if res3.Err != nil || res3.Data.(int) != 3 {
		t.Fatalf("res3=%+v", res3)
	}
}

func TestSchedulerIdempotencyNamespacedByPrincipalTenant(t *testing.T) {
	var calls atomic.Int64
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 8, MaxWait: time.Second}, func(_ context.Context, in any) (any, error) {
		calls.Add(1)
		return in, nil
	})
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	ctxA := schedulerTenantCtx(t, "tenant-a")
	ctxB := schedulerTenantCtx(t, "tenant-b")
	// RequestMeta.Tenant sengaja kosong: namespace harus berasal dari
	// principal terautentikasi, bukan metadata yang dipasok pemanggil.
	meta := RequestMeta{IdempotencyKey: "shared-key"}

	chA, err := s.SubmitRequest(ctxA, "hasil-a", meta)
	if err != nil {
		t.Fatalf("Submit A: %v", err)
	}
	resA := <-chA
	if resA.Err != nil || resA.Data.(string) != "hasil-a" {
		t.Fatalf("resA=%+v", resA)
	}

	chB, err := s.SubmitRequest(ctxB, "hasil-b", meta)
	if err != nil {
		t.Fatalf("Submit B: %v", err)
	}
	resB := <-chB
	if resB.Err != nil || resB.Data.(string) != "hasil-b" {
		t.Fatalf("tenant-b menerima hasil tenant-a: %+v", resB)
	}
	if calls.Load() != 2 {
		t.Fatalf("infer harus berjalan dua kali (satu per tenant), dapat %d", calls.Load())
	}

	// Principal yang sama tetap deduplikat tanpa eksekusi ulang.
	chA2, err := s.SubmitRequest(ctxA, "hasil-a-lagi", meta)
	if err != nil {
		t.Fatalf("Submit A ulang: %v", err)
	}
	resA2 := <-chA2
	if resA2.Err != nil || resA2.Data.(string) != "hasil-a" || calls.Load() != 2 {
		t.Fatalf("replay principal sama harus dedup: res=%+v calls=%d", resA2, calls.Load())
	}
}

func TestSchedulerRejectsDeclaredTenantMismatch(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 1, MaxWait: time.Millisecond}, func(_ context.Context, in any) (any, error) {
		return in, nil
	})
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	ctxA := schedulerTenantCtx(t, "tenant-a")
	if _, err := s.SubmitRequest(ctxA, 1, RequestMeta{Tenant: "tenant-b"}); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("tenant deklarasi berbeda err=%v, ingin ErrTenantMismatch", err)
	}
}

func TestSchedulerStopReleasesQueuedQuotaAndWaiters(t *testing.T) {
	manager, err := quota.NewManager(quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 2},
	}}})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	block := make(chan struct{})
	started := make(chan struct{}, 1)
	s, err := NewRequestSchedulerWithAdmission(
		SchedulerConfig{Workers: 1, QueueSize: 4, MaxWait: time.Second},
		AdmissionConfig{MaxQueue: 4, Quota: manager},
		func(_ context.Context, in any) (any, error) {
			select {
			case started <- struct{}{}:
			default:
			}
			<-block
			return in, nil
		},
	)
	if err != nil {
		t.Fatalf("NewRequestSchedulerWithAdmission: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}

	ctxA := schedulerTenantCtx(t, "tenant-a")
	active, err := s.SubmitRequest(ctxA, "aktif", RequestMeta{})
	if err != nil {
		t.Fatalf("Submit aktif: %v", err)
	}
	<-started

	meta := RequestMeta{Tenant: "tenant-a", IdempotencyKey: "queued-key"}
	queued, err := s.SubmitRequest(ctxA, "antre", meta)
	if err != nil {
		t.Fatalf("Submit antre: %v", err)
	}
	waiter, err := s.SubmitRequest(ctxA, "antre", meta)
	if err != nil {
		t.Fatalf("Submit duplikat: %v", err)
	}

	gauge := func() int64 {
		return manager.Usage(identity.TenantID("tenant-a")).Gauge[quota.DimensionConcurrency]
	}
	if got := gauge(); got != 2 {
		t.Fatalf("gauge konkurensi=%d, ingin 2 (aktif+antre)", got)
	}

	stopped := make(chan error, 1)
	go func() { stopped <- s.Stop() }()

	for i, ch := range []<-chan *Result{queued, waiter} {
		select {
		case res := <-ch:
			if !errors.Is(res.Err, errs.ErrInvalidState) {
				t.Fatalf("penerima antre ke-%d err=%v, ingin ErrInvalidState", i, res.Err)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("penerima antre ke-%d menggantung", i)
		}
	}

	deadline := time.Now().Add(2 * time.Second)
	for gauge() != 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if got := gauge(); got != 1 {
		t.Fatalf("gauge konkurensi=%d setelah drain, ingin 1 (hanya request aktif)", got)
	}

	close(block)
	if res := <-active; res.Err != nil {
		t.Fatalf("request aktif gagal: %v", res.Err)
	}
	if err := <-stopped; err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if got := gauge(); got != 0 {
		t.Fatalf("gauge konkurensi=%d setelah selesai, ingin 0", got)
	}
}
