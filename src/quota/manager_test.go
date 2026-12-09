package quota_test

import (
	"errors"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quota"
)

func TestOperatorOverrideNeedsAuthz(t *testing.T) {
	budget := quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionMemoryBytes: {MaxInFlight: 100},
	}}
	costs := map[quota.Dimension]int64{quota.DimensionMemoryBytes: 200}
	ctx := ctxTenant(t, "tenant-a")

	noEngine := mustManager(t, quota.Config{Default: budget})
	if _, err := noEngine.Reserve(ctx, costs, quota.ReserveOptions{BypassLimits: true}); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("bypass tanpa engine err=%v, ingin ErrUnauthorized", err)
	}

	denyEngine, err := authz.NewEngine(authz.Policy{Version: 1})
	if err != nil {
		t.Fatalf("NewEngine deny: %v", err)
	}
	denyMgr := mustManager(t, quota.Config{Default: budget, Engine: denyEngine})
	if _, err := denyMgr.Reserve(ctx, costs, quota.ReserveOptions{BypassLimits: true}); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("bypass tanpa rule allow err=%v, ingin ErrUnauthorized", err)
	}

	allowEngine, err := authz.NewEngine(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:        authz.EffectAllow,
		Actions:       []authz.Action{authz.ActionQuotaOverride},
		ResourceKinds: []authz.ResourceKind{authz.ResourceQuota},
	}}})
	if err != nil {
		t.Fatalf("NewEngine allow: %v", err)
	}
	allowMgr := mustManager(t, quota.Config{Default: budget, Engine: allowEngine})
	r, err := allowMgr.Reserve(ctx, costs, quota.ReserveOptions{BypassLimits: true})
	if err != nil {
		t.Fatalf("bypass dengan override sah harus boleh: %v", err)
	}
	if got := allowMgr.Usage("tenant-a").Gauge[quota.DimensionMemoryBytes]; got != 200 {
		t.Fatalf("bypass tetap tercatat di usage, gauge=%d", got)
	}
	r.Release()
}

func TestUpdateBudgetRaisesLimit(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 1},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1}
	r1, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve 1: %v", err)
	}
	if _, err := m.Reserve(ctx, costs, quota.ReserveOptions{}); err == nil {
		t.Fatal("Reserve kedua harus ditolak pada limit 1")
	}
	if err := m.UpdateBudget("tenant-a", quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 2},
	}}); err != nil {
		t.Fatalf("UpdateBudget: %v", err)
	}
	r2, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("sesudah limit dinaikkan harus boleh: %v", err)
	}
	r1.Release()
	r2.Release()
}

func TestWithReservationReleasesOnError(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 1},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	boom := errors.New("boom")
	err := m.WithReservation(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{}, func(r *quota.Reservation) error {
		if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 1 {
			t.Fatalf("di dalam fn gauge harus 1, dapat %d", got)
		}
		return boom
	})
	if !errors.Is(err, boom) {
		t.Fatalf("err fn harus diteruskan: %v", err)
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("gauge harus lepas sesudah fn gagal, dapat %d", got)
	}
}

func TestConcurrentReservationsRespectHardLimit(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 4},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	var successes atomic.Int64
	var wg sync.WaitGroup
	release := make(chan struct{})
	attempted := make(chan struct{}, 32)
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
			attempted <- struct{}{}
			if err != nil {
				return
			}
			successes.Add(1)
			<-release
			r.Release()
		}()
	}
	for i := 0; i < 32; i++ {
		select {
		case <-attempted:
		case <-time.After(10 * time.Second):
			t.Fatal("semua goroutine harus selesai mencoba Reserve")
		}
	}
	close(release)
	wg.Wait()
	if got := successes.Load(); got != 4 {
		t.Fatalf("reservasi sukses harus tepat 4 (limit keras), dapat %d", got)
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("gauge akhir harus 0, dapat %d", got)
	}
}

func TestForgetTenantOffboarding(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionRequests:    {WindowLimit: 10, Window: time.Minute},
		quota.DimensionConcurrency: {MaxInFlight: 5},
	}}})
	ctxA := ctxTenant(t, "tenant-a")
	ctxB := ctxTenant(t, "tenant-b")
	costs := map[quota.Dimension]int64{quota.DimensionRequests: 1, quota.DimensionConcurrency: 1}
	rA, err := m.Reserve(ctxA, costs, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		t.Fatalf("Reserve A: %v", err)
	}
	rB, err := m.Reserve(ctxB, costs, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		t.Fatalf("Reserve B: %v", err)
	}

	if !m.ForgetTenant("tenant-a") {
		t.Fatal("ForgetTenant harus melaporkan state terhapus")
	}
	if rA.Done() != true {
		t.Fatal("reservasi aktif tenant yang dilupakan harus Done")
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("usage tenant-a harus 0 sesudah lupa, dapat %d", got)
	}
	if got := m.Usage("tenant-b").Gauge[quota.DimensionConcurrency]; got != 1 {
		t.Fatalf("tenant-b tidak boleh terpengaruh, gauge=%d", got)
	}
	// Idempotency tenant-a mulai dari nol sesudah offboarding.
	rA2, err := m.Reserve(ctxA, costs, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		t.Fatalf("Reserve A sesudah lupa: %v", err)
	}
	if rA2.Done() {
		t.Fatal("reservasi baru sesudah offboarding harus aktif")
	}
	rA.Release()
	rA2.Release()
	rB.Release()
	if m.ForgetTenant("tenant-tidak-ada") {
		t.Fatal("ForgetTenant tenant tanpa state harus false")
	}
}

func overrideEngine(t *testing.T) *authz.Engine {
	t.Helper()
	engine, err := authz.NewEngine(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:        authz.EffectAllow,
		Actions:       []authz.Action{authz.ActionQuotaOverride},
		ResourceKinds: []authz.ResourceKind{authz.ResourceQuota},
	}}})
	if err != nil {
		t.Fatalf("NewEngine allow: %v", err)
	}
	return engine
}

func TestIdempotencyRejectsChangedBypassOption(t *testing.T) {
	m := mustManager(t, quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionConcurrency: {MaxInFlight: 1},
		}},
		Engine: overrideEngine(t),
	})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1}

	bypassed, err := m.Reserve(ctx, costs, quota.ReserveOptions{IdempotencyKey: "k1", BypassLimits: true})
	if err != nil {
		t.Fatalf("Reserve bypass: %v", err)
	}
	if _, err := m.Reserve(ctx, costs, quota.ReserveOptions{IdempotencyKey: "k1"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("retry tanpa bypass err=%v, ingin ErrInvalidArgument", err)
	}
	bypassed.Release()

	normal, err := m.Reserve(ctx, costs, quota.ReserveOptions{IdempotencyKey: "k2"})
	if err != nil {
		t.Fatalf("Reserve normal: %v", err)
	}
	defer normal.Release()
	if _, err := m.Reserve(ctx, costs, quota.ReserveOptions{IdempotencyKey: "k2", BypassLimits: true}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("retry dengan bypass err=%v, ingin ErrInvalidArgument", err)
	}
}

func TestBypassStillRejectsCounterOverflow(t *testing.T) {
	m := mustManager(t, quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionMemoryBytes: {MaxInFlight: 100},
		}},
		Engine: overrideEngine(t),
	})
	ctx := ctxTenant(t, "tenant-a")

	first, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionMemoryBytes: 1}, quota.ReserveOptions{BypassLimits: true})
	if err != nil {
		t.Fatalf("Reserve awal: %v", err)
	}
	defer first.Release()

	_, err = m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionMemoryBytes: math.MaxInt64}, quota.ReserveOptions{BypassLimits: true})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) || !exceeded.Permanent {
		t.Fatalf("overflow gauge saat bypass err=%v, ingin ExceededError permanen", err)
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionMemoryBytes]; got != 1 {
		t.Fatalf("penolakan overflow tidak boleh mengubah gauge, dapat %d", got)
	}
}

func TestImpossibleCostsArePermanent(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 2},
		quota.DimensionRequests:    {WindowLimit: 2, Window: time.Minute},
	}}})
	ctx := ctxTenant(t, "tenant-a")

	_, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 3}, quota.ReserveOptions{})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) || !exceeded.Permanent {
		t.Fatalf("biaya di atas MaxInFlight err=%v, ingin permanen", err)
	}
	_, err = m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionRequests: 3}, quota.ReserveOptions{})
	if !errors.As(err, &exceeded) || !exceeded.Permanent {
		t.Fatalf("biaya di atas WindowLimit err=%v, ingin permanen", err)
	}
}

func TestReservationExpiresAtConcurrentRelease(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 1},
	}}})
	res, err := m.Reserve(ctxTenant(t, "tenant-a"), map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve: %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				_ = res.ExpiresAt()
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		res.Release()
	}()
	wg.Wait()
	if !res.Done() {
		t.Fatal("reservasi harus sudah dilepas")
	}
}

func TestNoisyNeighborTenantIsolation(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 1},
		quota.DimensionRequests:    {WindowLimit: 2, Window: time.Minute},
	}}})
	ctxA := ctxTenant(t, "tenant-a")
	ctxB := ctxTenant(t, "tenant-b")
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1, quota.DimensionRequests: 1}

	held, err := m.Reserve(ctxA, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve A: %v", err)
	}
	if _, err := m.Reserve(ctxA, costs, quota.ReserveOptions{}); err == nil {
		t.Fatal("tenant-a yang berisik harus ditolak pada limitnya sendiri")
	}
	// Tetangga yang berisik tidak menghabiskan anggaran tenant-b.
	rB, err := m.Reserve(ctxB, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("tenant-b harus tetap dapat reservasi penuh: %v", err)
	}
	rB.Release()
	held.Release()
	if _, err := m.Reserve(ctxA, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{}); err != nil {
		t.Fatalf("tenant-a harus pulih sesudah release: %v", err)
	}
}

func TestRetryStormSameIdempotencyKeyChargedOnce(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionRequests:    {WindowLimit: 100, Window: time.Minute},
		quota.DimensionConcurrency: {MaxInFlight: 10},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionRequests: 1, quota.DimensionConcurrency: 1}
	opts := quota.ReserveOptions{IdempotencyKey: "storm-1"}

	start := make(chan struct{})
	var wg sync.WaitGroup
	var failures atomic.Int64
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			r, err := m.Reserve(ctx, costs, opts)
			if err != nil {
				failures.Add(1)
				return
			}
			_ = r
		}()
	}
	close(start)
	wg.Wait()
	if failures.Load() != 0 {
		t.Fatalf("retry storm tidak boleh gagal, failures=%d", failures.Load())
	}
	usage := m.Usage("tenant-a")
	if usage.Window[quota.DimensionRequests] != 1 {
		t.Fatalf("window harus terbebankan tepat sekali, dapat %d", usage.Window[quota.DimensionRequests])
	}
	if usage.Gauge[quota.DimensionConcurrency] != 1 {
		t.Fatalf("gauge harus tepat 1, dapat %d", usage.Gauge[quota.DimensionConcurrency])
	}
}
