package serving

import (
	"fmt"
	"net/http"
	"sync"
	"time"
)

// RateLimiter adalah token bucket global yang aman dipakai konkuren. Batasnya
// berlaku untuk seluruh klien; isolasi per klien belum disediakan.
type RateLimiter struct {
	mu     sync.Mutex
	rate   float64
	burst  float64
	tokens float64
	last   time.Time
	now    func() time.Time
}

// NewRateLimiter membuat limiter dengan laju token per detik dan burst maksimum.
func NewRateLimiter(ratePerSecond float64, burst int) (*RateLimiter, error) {
	return newRateLimiter(ratePerSecond, burst, time.Now)
}

func newRateLimiter(ratePerSecond float64, burst int, now func() time.Time) (*RateLimiter, error) {
	if ratePerSecond <= 0 {
		return nil, fmt.Errorf("serving: rate must be positive")
	}
	if burst < 1 {
		return nil, fmt.Errorf("serving: burst must be at least 1")
	}
	if now == nil {
		now = time.Now
	}
	return &RateLimiter{
		rate:   ratePerSecond,
		burst:  float64(burst),
		tokens: float64(burst),
		last:   now(),
		now:    now,
	}, nil
}

// Allow mengambil satu token bila tersedia.
func (l *RateLimiter) Allow() bool {
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	if elapsed := now.Sub(l.last).Seconds(); elapsed > 0 {
		l.tokens += elapsed * l.rate
		if l.tokens > l.burst {
			l.tokens = l.burst
		}
		l.last = now
	}
	if l.tokens < 1 {
		return false
	}
	l.tokens--
	return true
}

// Hook adalah adaptor untuk Config.RateLimit.
func (l *RateLimiter) Hook(*http.Request) error {
	if l.Allow() {
		return nil
	}
	return fmt.Errorf("rate limit exceeded")
}
