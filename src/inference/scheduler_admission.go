package inference

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quota"
)

// RequestClass mengelompokkan request untuk fairness/admission.
type RequestClass string

const (
	RequestClassInteractive RequestClass = "interactive"
	RequestClassBatch       RequestClass = "batch"
	RequestClassBackground  RequestClass = "background"
)

func (c RequestClass) Valid() bool {
	switch c {
	case RequestClassInteractive, RequestClassBatch, RequestClassBackground:
		return true
	default:
		return false
	}
}

// RequestPriority menentukan prioritas relatif (lebih besar = lebih penting).
type RequestPriority int

const (
	PriorityLow    RequestPriority = 0
	PriorityNormal RequestPriority = 10
	PriorityHigh   RequestPriority = 20
)

// CostEstimate adalah estimasi biaya request untuk admission.
type CostEstimate struct {
	PromptTokens  int
	MaxNewTokens  int
	TotalTokens   int
	ContextTokens int
	KVBytes       int64
	MemoryBytes   int64
}

func (c CostEstimate) Normalize() CostEstimate {
	if c.PromptTokens < 0 {
		c.PromptTokens = 0
	}
	if c.MaxNewTokens < 0 {
		c.MaxNewTokens = 0
	}
	if c.TotalTokens <= 0 {
		c.TotalTokens = c.PromptTokens + c.MaxNewTokens
	}
	if c.ContextTokens < 0 {
		c.ContextTokens = 0
	}
	if c.KVBytes < 0 {
		c.KVBytes = 0
	}
	if c.MemoryBytes < 0 {
		c.MemoryBytes = 0
	}
	return c
}

// RequestMeta adalah metadata admission/scheduling.
type RequestMeta struct {
	Class          RequestClass
	Priority       RequestPriority
	Deadline       time.Time
	Cost           CostEstimate
	Tenant         string
	ModelKey       string
	IdempotencyKey string
}

func (m RequestMeta) withDefaults() RequestMeta {
	if !m.Class.Valid() {
		m.Class = RequestClassInteractive
	}
	m.Cost = m.Cost.Normalize()
	return m
}

// AdmissionConfig membatasi admission scheduler.
type AdmissionConfig struct {
	MaxQueue               int
	MaxActiveRequests      int
	MaxQueuedTokens        int
	MaxActiveTokens        int
	MaxReservedKVBytes     int64
	MaxReservedMemoryBytes int64
	DefaultQueueWait       time.Duration
	Adaptive               bool
	AdaptiveMinQueue       int
	AdaptiveMinActive      int
	// Quota, bila diisi, menegakkan budget per tenant dari
	// src/quota pada setiap request yang diterima scheduler
	// (T22.4). Principal terautentikasi wajib ada di konteks
	// SubmitRequest; biaya request/token/KV/memory dibebankan
	// atomik saat request diterima dan dilepas saat selesai.
	// Nil berarti hanya admission global di bawah.
	Quota *quota.Manager
}

func (c AdmissionConfig) Validate() error {
	if c.MaxQueue < 0 || c.MaxActiveRequests < 0 || c.MaxQueuedTokens < 0 || c.MaxActiveTokens < 0 || c.AdaptiveMinQueue < 0 || c.AdaptiveMinActive < 0 {
		return fmt.Errorf("%w: admission limits must not be negative", errs.ErrInvalidArgument)
	}
	if c.MaxReservedKVBytes < 0 || c.MaxReservedMemoryBytes < 0 {
		return fmt.Errorf("%w: admission byte limits must not be negative", errs.ErrInvalidArgument)
	}
	if c.DefaultQueueWait < 0 {
		return fmt.Errorf("%w: admission queue wait must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

type admissionState struct {
	activeRequests int
	queuedTokens   int
	activeTokens   int
	reservedKV     int64
	reservedMem    int64
}

func (s *RequestScheduler) admit(meta RequestMeta, queueLen int, maxWait time.Duration) error {
	cfg := s.admission
	maxQueue := cfg.MaxQueue
	maxActive := cfg.MaxActiveRequests
	if cfg.Adaptive {
		pressure := 0.0
		if cfg.MaxReservedKVBytes > 0 {
			pressure = float64(s.adm.reservedKV) / float64(cfg.MaxReservedKVBytes)
		}
		if cfg.MaxReservedMemoryBytes > 0 {
			p2 := float64(s.adm.reservedMem) / float64(cfg.MaxReservedMemoryBytes)
			if p2 > pressure {
				pressure = p2
			}
		}
		qp := PressureSample{QueueLen: queueLen, Active: s.adm.activeRequests, MemoryPressure: pressure}
		if maxQueue > 0 {
			maxQueue = AdaptiveLimits(maxQueue, max(cfg.AdaptiveMinQueue, 1), qp)
		}
		if maxActive > 0 {
			maxActive = AdaptiveLimits(maxActive, max(cfg.AdaptiveMinActive, 1), qp)
		}
	}
	if maxQueue > 0 && queueLen >= maxQueue && maxWait <= 0 {
		return fmt.Errorf("%w: scheduler queue full", errs.ErrResourceExhausted)
	}
	// Limit aktif ditegakkan tanpa syarat antrean: cabang lama
	// mensyaratkan queue penuh sekaligus sehingga tidak pernah
	// tercapai (subset dari pemeriksaan queue-full di atas), dan
	// MaxActiveTokens tidak pernah dibandingkan sama sekali
	// (regresi D3-1). SubmitRequest memperlakukan error ini sebagai
	// "tidak ada ruang" dan menunggu bila maxWait mengizinkan.
	if maxActive > 0 && s.adm.activeRequests >= maxActive {
		return fmt.Errorf("%w: scheduler active request limit reached", errs.ErrResourceExhausted)
	}
	if cfg.MaxActiveTokens > 0 && s.adm.activeTokens+meta.Cost.TotalTokens > cfg.MaxActiveTokens {
		return fmt.Errorf("%w: scheduler active token limit reached", errs.ErrResourceExhausted)
	}
	if cfg.MaxQueuedTokens > 0 && s.adm.queuedTokens+meta.Cost.TotalTokens > cfg.MaxQueuedTokens {
		return fmt.Errorf("%w: scheduler queued token budget exceeded", errs.ErrResourceExhausted)
	}

	if cfg.MaxReservedKVBytes > 0 && s.adm.reservedKV+meta.Cost.KVBytes > cfg.MaxReservedKVBytes {
		return fmt.Errorf("%w: scheduler KV memory budget exceeded", errs.ErrResourceExhausted)
	}
	if cfg.MaxReservedMemoryBytes > 0 && s.adm.reservedMem+meta.Cost.MemoryBytes > cfg.MaxReservedMemoryBytes {
		return fmt.Errorf("%w: scheduler memory budget exceeded", errs.ErrResourceExhausted)
	}
	if limit, ok := s.fairCfg.MaxPerClass[meta.Class]; ok && limit > 0 {
		if s.classActive[meta.Class] >= limit {
			return fmt.Errorf("%w: scheduler class concurrency limit reached", errs.ErrResourceExhausted)
		}
	}
	if !meta.Deadline.IsZero() && time.Now().After(meta.Deadline) {
		return fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)
	}
	_ = context.Background()
	return nil
}
