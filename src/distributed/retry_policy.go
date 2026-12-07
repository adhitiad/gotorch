package distributed

import (
	"context"
	"errors"
	"math/rand"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// IdempotencyKey adalah kunci unik untuk mengidentifikasi operasi yang dapat diulang
// dengan aman tanpa efek samping ganda.
type IdempotencyKey string

// RetryBudget mengatur batas jumlah retry untuk operasi terdistribusi.
type RetryBudget struct {
	mu            sync.Mutex
	maxAttempts   int
	remaining     map[IdempotencyKey]int
	resetInterval time.Duration
	lastReset     time.Time
}

// NewRetryBudget membuat RetryBudget baru dengan batas maksimum percobaan.
func NewRetryBudget(maxAttempts int, resetInterval time.Duration) *RetryBudget {
	if maxAttempts <= 0 {
		maxAttempts = 1
	}
	return &RetryBudget{
		maxAttempts:   maxAttempts,
		remaining:     make(map[IdempotencyKey]int),
		resetInterval: resetInterval,
		lastReset:     time.Now(),
	}
}

// CanRetry memeriksa apakah operasi dengan kunci idempotensi tertentu masih dapat diulang.
func (rb *RetryBudget) CanRetry(key IdempotencyKey) bool {
	rb.mu.Lock()
	defer rb.mu.Unlock()

	rb.maybeReset()

	remaining, ok := rb.remaining[key]
	if !ok {
		// Kunci baru: alokasi budget penuh.
		rb.remaining[key] = rb.maxAttempts
		return true
	}

	return remaining > 0
}

// Consume mengurangi budget retry untuk kunci idempotensi tertentu.
// Mengembalikan false jika budget telah habis.
func (rb *RetryBudget) Consume(key IdempotencyKey) bool {
	rb.mu.Lock()
	defer rb.mu.Unlock()

	rb.maybeReset()

	remaining, ok := rb.remaining[key]
	if !ok {
		rb.remaining[key] = rb.maxAttempts
		remaining = rb.maxAttempts
	}

	if remaining <= 0 {
		return false
	}

	rb.remaining[key] = remaining - 1
	return true
}

// Reset mengatur ulang budget retry untuk kunci tertentu.
func (rb *RetryBudget) Reset(key IdempotencyKey) {
	rb.mu.Lock()
	defer rb.mu.Unlock()
	rb.remaining[key] = rb.maxAttempts
}

// maybeReset mengatur ulang semua budget jika interval reset telah terlewati.
// Dipanggil dengan mutex sudah dihold.
func (rb *RetryBudget) maybeReset() {
	if time.Since(rb.lastReset) >= rb.resetInterval {
		for key := range rb.remaining {
			rb.remaining[key] = rb.maxAttempts
		}
		rb.lastReset = time.Now()
	}
}

// MaxAttempts mengembalikan batas maksimum percobaan per kunci.
func (rb *RetryBudget) MaxAttempts() int {
	rb.mu.Lock()
	defer rb.mu.Unlock()
	return rb.maxAttempts
}

// Remaining mengembalikan jumlah percobaan yang tersisa untuk kunci tertentu.
func (rb *RetryBudget) Remaining(key IdempotencyKey) int {
	rb.mu.Lock()
	defer rb.mu.Unlock()

	rb.maybeReset()
	remaining, ok := rb.remaining[key]
	if !ok {
		return rb.maxAttempts
	}
	return remaining
}

// IdempotencyStore menyimpan hasil operasi yang telah selesai untuk
// menghindari eksekusi ganda dengan kunci yang sama.
type IdempotencyStore struct {
	mu      sync.Mutex
	results map[IdempotencyKey]interface{}
	ttl     time.Duration
	ttlMap  map[IdempotencyKey]time.Time
}

// NewIdempotencyStore membuat IdempotencyStore baru.
func NewIdempotencyStore(ttl time.Duration) *IdempotencyStore {
	return &IdempotencyStore{
		results: make(map[IdempotencyKey]interface{}),
		ttlMap:  make(map[IdempotencyKey]time.Time),
		ttl:     ttl,
	}
}

// Get mengembalikan hasil operasi jika sudah ada dalam store.
func (is *IdempotencyStore) Get(key IdempotencyKey) (interface{}, bool) {
	is.mu.Lock()
	defer is.mu.Unlock()

	is.maybeExpire()

	result, ok := is.results[key]
	return result, ok
}

// Set menyimpan hasil operasi dengan kunci idempotensi tertentu.
func (is *IdempotencyStore) Set(key IdempotencyKey, result interface{}) {
	is.mu.Lock()
	defer is.mu.Unlock()

	is.results[key] = result
	is.ttlMap[key] = time.Now().Add(is.ttl)
}

// Delete menghapus entri dari store.
func (is *IdempotencyStore) Delete(key IdempotencyKey) {
	is.mu.Lock()
	defer is.mu.Unlock()

	delete(is.results, key)
	delete(is.ttlMap, key)
}

// maybeExpire menghapus entri yang telah melewati TTL.
// Dipanggil dengan mutex sudah dihold.
func (is *IdempotencyStore) maybeExpire() {
	now := time.Now()
	for key, expiry := range is.ttlMap {
		if now.After(expiry) {
			delete(is.results, key)
			delete(is.ttlMap, key)
		}
	}
}

// Len mengembalikan jumlah entri dalam store.
func (is *IdempotencyStore) Len() int {
	is.mu.Lock()
	defer is.mu.Unlock()
	is.maybeExpire()
	return len(is.results)
}

// RetryPolicy adalah kebijakan retry untuk operasi terdistribusi.
type RetryPolicy struct {
	// MaxAttempts adalah jumlah maksimum percobaan.
	MaxAttempts int
	// InitialBackoff adalah jeda awal antara retry.
	InitialBackoff time.Duration
	// MaxBackoff adalah jeda maksimum antara retry.
	MaxBackoff time.Duration
	// Multiplier adalah faktor perkalian untuk backoff eksponensial.
	Multiplier float64
	// Jitter menambahkan keacakan pada jeda untuk menghindari thundering herd.
	Jitter float64
}

// DefaultRetryPolicy mengembalikan kebijakan retry default.
func DefaultRetryPolicy() RetryPolicy {
	return RetryPolicy{
		MaxAttempts:    3,
		InitialBackoff: 100 * time.Millisecond,
		MaxBackoff:     30 * time.Second,
		Multiplier:     2.0,
		Jitter:         0.1,
	}
}

// ComputeBackoff menghitung jeda untuk percobaan ke-n (dimulai dari 1).
func (rp RetryPolicy) ComputeBackoff(attempt int) time.Duration {
	if attempt <= 0 {
		attempt = 1
	}

	backoff := float64(rp.InitialBackoff)
	for i := 1; i < attempt; i++ {
		backoff *= float64(rp.Multiplier)
	}

	if backoff > float64(rp.MaxBackoff) {
		backoff = float64(rp.MaxBackoff)
	}

	// Tambahkan jitter untuk menghindari thundering herd.
	if rp.Jitter > 0 {
		jitterRange := backoff * rp.Jitter
		backoff += float64(int64(rp.jitterInt64(int64(jitterRange))))
	}

	return time.Duration(backoff)
}

// jitterInt64 menghasilkan bilangan acak dalam rentang [0, n).
// Digunakan untuk jitter pada backoff.
func (rp RetryPolicy) jitterInt64(n int64) int64 {
	if n <= 0 {
		return 0
	}
	return rand.Int63n(n)
}

// RetryResult adalah hasil dari satu percobaan retry.
type RetryResult struct {
	// Attempt adalah nomor percobaan (dimulai dari 1).
	Attempt int
	// Err adalah error dari percobaan, atau nil jika berhasil.
	Err error
	// Retryable menunjukkan apakah error dapat diulang.
	Retryable bool
}

// RetryExecutor mengeksekusi fungsi dengan retry policy yang ditentukan.
type RetryExecutor struct {
	policy RetryPolicy
	budget *RetryBudget
	store  *IdempotencyStore
}

// NewRetryExecutor membuat RetryExecutor baru. Policy nol memakai
// DefaultRetryPolicy (konsisten dengan TCPTransportConfig.Retry); policy
// parsial dengan MaxAttempts positif dipakai apa adanya.
func NewRetryExecutor(policy RetryPolicy, budget *RetryBudget, store *IdempotencyStore) *RetryExecutor {
	if policy == (RetryPolicy{}) {
		policy = DefaultRetryPolicy()
	}
	return &RetryExecutor{
		policy: policy,
		budget: budget,
		store:  store,
	}
}

// Execute mengeksekusi fungsi fn dengan retry. Jika fn mengembalikan error yang
// retryable dan budget masih tersedia, fungsi akan diulang.
func (re *RetryExecutor) Execute(ctx context.Context, key IdempotencyKey, fn func() error) error {
	// Cek apakah hasil sudah ada dalam idempotency store.
	if re.store != nil {
		if result, ok := re.store.Get(key); ok {
			if err, ok := result.(error); ok && err != nil {
				return err
			}
			return nil
		}
	}

	var lastErr error
	attempts := re.policy.MaxAttempts
	if attempts < 1 {
		attempts = 1 // policy nol selalu mengeksekusi fn minimal satu kali
	}
	for attempt := 1; attempt <= attempts; attempt++ {
		// Cek budget retry.
		if re.budget != nil && !re.budget.CanRetry(key) {
			if lastErr != nil {
				return lastErr
			}
			return errors.New("retry budget exhausted")
		}

		// Cek konteks.
		if err := ctx.Err(); err != nil {
			return err
		}

		// Eksekusi fungsi.
		err := fn()
		if err == nil {
			// Berhasil: simpan ke idempotency store.
			if re.store != nil {
				re.store.Set(key, nil)
			}
			return nil
		}

		lastErr = err

		// Cek apakah error adalah retryable.
		if !isRetryable(err) {
			return err
		}

		// Konsumsi budget retry.
		if re.budget != nil && !re.budget.Consume(key) {
			return lastErr
		}

		// Tunggu sebelum retry berikutnya.
		backoff := re.policy.ComputeBackoff(attempt)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(backoff):
			// Lanjutkan ke percobaan berikutnya.
		}
	}

	return lastErr
}

// isRetryable memeriksa apakah error adalah retryable.
func isRetryable(err error) bool {
	if err == nil {
		return false
	}

	// ResourceLimitError biasanya tidak retryable (kecuali overload sementara).
	if errors.Is(err, errs.ErrResourceExhausted) {
		return true // Overload dapat diulang.
	}

	// context.Canceled dan context.DeadlineExceeded tidak retryable (dihandle oleh caller).
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}

	// ErrInvalidArgument, ErrInvalidState, dll biasanya tidak retryable.
	if errors.Is(err, errs.ErrInvalidArgument) ||
		errors.Is(err, errs.ErrInvalidState) ||
		errors.Is(err, errs.ErrInvalidGraph) ||
		errors.Is(err, errs.ErrInvalidGraph) {
		return false
	}

	// Secara default, anggap error tidak retryable kecuali disebutkan lain.
	return false
}

// withRetry adalah helper untuk mengeksekusi fungsi dengan retry policy.
func withRetry(ctx context.Context, policy RetryPolicy, budget *RetryBudget, store *IdempotencyStore, key IdempotencyKey, fn func() error) error {
	executor := NewRetryExecutor(policy, budget, store)
	return executor.Execute(ctx, key, fn)
}

// EnsureRetryBudget memastikan budget retry tersedia untuk kunci tertentu.
func EnsureRetryBudget(budget *RetryBudget, key IdempotencyKey) error {
	if budget == nil {
		return nil
	}
	if !budget.CanRetry(key) {
		return errors.New("retry budget exhausted")
	}
	return nil
}

// ConsumeRetryBudget mengonsumsi satu budget retry untuk kunci tertentu.
func ConsumeRetryBudget(budget *RetryBudget, key IdempotencyKey) bool {
	if budget == nil {
		return true
	}
	return budget.Consume(key)
}

// RetryResultFromError membuat RetryResult dari error.
func RetryResultFromError(attempt int, err error) RetryResult {
	return RetryResult{
		Attempt:   attempt,
		Err:       err,
		Retryable: isRetryable(err),
	}
}

// ResetRetryBudget mengatur ulang budget retry untuk kunci tertentu.
func ResetRetryBudget(budget *RetryBudget, key IdempotencyKey) {
	if budget != nil {
		budget.Reset(key)
	}
}

// RemainingRetryBudget mengembalikan budget retry yang tersisa untuk kunci tertentu.
func RemainingRetryBudget(budget *RetryBudget, key IdempotencyKey) int {
	if budget == nil {
		return 0
	}
	return budget.Remaining(key)
}
