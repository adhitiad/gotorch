package quota_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/quota"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

func ctxTenant(t *testing.T, tenant string) context.Context {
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

func mustManager(t *testing.T, cfg quota.Config) *quota.Manager {
	t.Helper()
	m, err := quota.NewManager(cfg)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	return m
}

func TestLimitValidate(t *testing.T) {
	if err := (quota.DimensionLimit{WindowLimit: 10}).Validate(); err == nil {
		t.Fatal("WindowLimit tanpa Window harus ditolak")
	}
	if err := (quota.DimensionLimit{RatePerSecond: math.NaN()}).Validate(); err == nil {
		t.Fatal("rate NaN harus ditolak")
	}
	if err := (quota.DimensionLimit{MaxInFlight: -1}).Validate(); err == nil {
		t.Fatal("limit negatif harus ditolak")
	}
	if err := quota.Dimension("bogus").Validate(); err == nil {
		t.Fatal("dimensi tidak dikenal harus ditolak")
	}
	for _, dim := range quota.AllDimensions() {
		if err := dim.Validate(); err != nil {
			t.Fatalf("AllDimensions memuat dimensi tidak valid %q", dim)
		}
	}
}

func TestGaugeLimitAndRelease(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 2},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	r1, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve 1: %v", err)
	}
	r2, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve 2: %v", err)
	}
	_, err = m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) {
		t.Fatalf("err=%v, ingin *ExceededError", err)
	}
	if exceeded.Dimension != quota.DimensionConcurrency {
		t.Fatalf("dimensi salah: %s", exceeded.Dimension)
	}
	if !errors.Is(err, quota.ErrQuotaExceeded) || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("errors.Is gagal untuk kedua sentinel: %v", err)
	}
	r1.Release()
	r1.Release()
	if !r1.Done() {
		t.Fatal("r1 harus Done setelah Release")
	}
	r3, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve sesudah Release harus boleh: %v", err)
	}
	r2.Release()
	r3.Release()
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("gauge akhir harus 0, dapat %d", got)
	}
}

func TestAtomicMultiDimension(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 10},
		quota.DimensionMemoryBytes: {MaxInFlight: 100},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	_, err := m.Reserve(ctx, map[quota.Dimension]int64{
		quota.DimensionConcurrency: 1,
		quota.DimensionMemoryBytes: 200,
	}, quota.ReserveOptions{})
	if err == nil {
		t.Fatal("reserve multi-dimensi yang melampaui satu dimensi harus ditolak")
	}
	usage := m.Usage("tenant-a")
	if usage.Gauge[quota.DimensionConcurrency] != 0 || usage.Gauge[quota.DimensionMemoryBytes] != 0 {
		t.Fatalf("penolakan tidak boleh membebankan dimensi mana pun: %+v", usage.Gauge)
	}
}

func TestWindowLimitAndReset(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0)}
	m := mustManager(t, quota.Config{
		Now: clock.Now,
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionRequests: {WindowLimit: 2, Window: time.Minute},
		}},
	})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionRequests: 1}
	for i := 0; i < 2; i++ {
		r, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
		if err != nil {
			t.Fatalf("Reserve %d: %v", i, err)
		}
		r.Release()
	}
	_, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) || exceeded.RetryAfter <= 0 {
		t.Fatalf("window penuh harus ExceededError dengan RetryAfter>0: %v", err)
	}
	clock.Advance(time.Minute)
	r, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("window baru harus boleh: %v", err)
	}
	r.Release()
	if got := m.Usage("tenant-a").Window[quota.DimensionRequests]; got != 1 {
		t.Fatalf("window usage harus 1 pada window baru, dapat %d", got)
	}
}

func TestTokenBucketBurstAndRefill(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0)}
	m := mustManager(t, quota.Config{
		Now: clock.Now,
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionTokens: {RatePerSecond: 1, Burst: 2},
		}},
	})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionTokens: 1}
	for i := 0; i < 2; i++ {
		r, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
		if err != nil {
			t.Fatalf("Reserve burst %d: %v", i, err)
		}
		r.Release()
	}
	_, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) || exceeded.RetryAfter != time.Second {
		t.Fatalf("bucket kosong harus RetryAfter=1s: %v (%+v)", err, exceeded)
	}
	_, err = m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionTokens: 3}, quota.ReserveOptions{})
	if !errors.As(err, &exceeded) || !exceeded.Permanent {
		t.Fatalf("biaya melebihi burst harus Permanent: %v", err)
	}
	clock.Advance(time.Second)
	r, err := m.Reserve(ctx, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("refill 1 detik harus cukup untuk 1 token: %v", err)
	}
	r.Release()
}

func TestIdempotentRetryDoesNotDoubleCharge(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionRequests:    {WindowLimit: 10, Window: time.Minute},
		quota.DimensionConcurrency: {MaxInFlight: 5},
	}}})
	ctx := ctxTenant(t, "tenant-a")
	costs := map[quota.Dimension]int64{quota.DimensionRequests: 1, quota.DimensionConcurrency: 1}
	opts := quota.ReserveOptions{IdempotencyKey: "req-42"}
	r1, err := m.Reserve(ctx, costs, opts)
	if err != nil {
		t.Fatalf("Reserve pertama: %v", err)
	}
	r2, err := m.Reserve(ctx, costs, opts)
	if err != nil {
		t.Fatalf("retry idempoten: %v", err)
	}
	usage := m.Usage("tenant-a")
	if usage.Gauge[quota.DimensionConcurrency] != 1 || usage.Window[quota.DimensionRequests] != 1 {
		t.Fatalf("retry tidak boleh membebankan ulang: %+v", usage)
	}
	r1.Release()
	if !r2.Done() {
		t.Fatal("handle retry berbagi core yang sama; harus Done setelah Release")
	}
	r3, err := m.Reserve(ctx, costs, opts)
	if err != nil {
		t.Fatalf("retry sesudah selesai: %v", err)
	}
	// Reservasi yang sudah lepas tidak boleh dihidupkan kembali sebagai
	// handle Done gratis: retry sesudah Release adalah reservasi baru
	// yang membebankan ulang window/gauge.
	if r3.Done() {
		t.Fatal("retry sesudah selesai harus menjadi reservasi aktif baru, bukan handle Done")
	}
	if got := m.Usage("tenant-a").Window[quota.DimensionRequests]; got != 2 {
		t.Fatalf("window harus membebankan ulang menjadi 2, dapat %d", got)
	}
	r3.Release()
	_, err = m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionRequests: 2}, opts)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("kunci sama dengan biaya berbeda err=%v, ingin ErrInvalidArgument", err)
	}
}

func TestReservationTTLExpiryFreesGauge(t *testing.T) {
	clock := &fakeClock{now: time.Unix(3600, 0)}
	m := mustManager(t, quota.Config{
		Now: clock.Now,
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionConcurrency: {MaxInFlight: 1},
		}},
	})
	ctx := ctxTenant(t, "tenant-a")
	r, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{TTL: 10 * time.Second})
	if err != nil {
		t.Fatalf("Reserve: %v", err)
	}
	clock.Advance(11 * time.Second)
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("lease kedaluwarsa harus disapu, gauge=%d", got)
	}
	if !r.Done() {
		t.Fatal("reservasi kedaluwarsa harus Done setelah sweep")
	}
	r2, err := m.Reserve(ctx, map[quota.Dimension]int64{quota.DimensionConcurrency: 1}, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("slot harus bebas sesudah expiry: %v", err)
	}
	r2.Release()
}

func TestRequiresAuthenticatedTenantAndLiveContext(t *testing.T) {
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionConcurrency: {MaxInFlight: 10},
	}}})
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1}
	if _, err := m.Reserve(context.Background(), costs, quota.ReserveOptions{}); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("tanpa principal err=%v, ingin ErrUnauthenticated", err)
	}
	local := identity.Principal{Kind: identity.PrincipalLocal, ID: "app", AuthMethod: identity.AuthLocal}
	ctxLocal, err := identity.WithPrincipal(context.Background(), local)
	if err != nil {
		t.Fatalf("WithPrincipal lokal: %v", err)
	}
	if _, err := m.Reserve(ctxLocal, costs, quota.ReserveOptions{}); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("principal lokal tanpa tenant err=%v, ingin ErrUnauthenticated", err)
	}
	ctx, cancel := context.WithCancel(ctxTenant(t, "tenant-a"))
	cancel()
	if _, err := m.Reserve(ctx, costs, quota.ReserveOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("ctx batal err=%v, ingin context.Canceled", err)
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionConcurrency]; got != 0 {
		t.Fatalf("tidak boleh ada charge dari reserve gagal, gauge=%d", got)
	}
}
