package inference

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/observability"
)

// ModelSession adalah sesi inferensi terikat pada satu LoadedModel. Sesi
// menanggani pembatasan batch, antrean, pembatalan konteks, dan penutupan
// deterministik.
type ModelSession struct {
	mu           sync.RWMutex
	status       SessionStatus
	model        LoadedModel
	maxBatch     int
	infer        func(ctx context.Context, input any) (any, error)
	sem          chan struct{}
	inflight     sync.WaitGroup
	ctx          context.Context
	cancel       context.CancelFunc
	stopping     chan struct{}
	done         chan struct{}
	stats        SessionStats
	budget       *memory.Budget
	requestBytes int64
}

// SessionOptions mengontrol pembuatan sesi model.
type SessionOptions struct {
	MaxBatch int
	// Budget, bila diisi bersama RequestBytes, dipakai untuk admission
	// control per-request di Infer: setiap panggilan Infer mereservasi
	// RequestBytes pada kategori request staging sebelum inferensi jalan
	// dan melepasnya setelah selesai.
	Budget       *memory.Budget
	RequestBytes int64
}

// NewModelSession membuat sesi inferensi baru untuk model yang dimuat.
// maxBatch harus positif; model harus non-nil.
func NewModelSession(model LoadedModel, maxBatch int) (*ModelSession, error) {
	return NewModelSessionWithOptions(model, SessionOptions{MaxBatch: maxBatch})
}

// NewModelSessionWithOptions membuat sesi dengan admission control
// per-request opsional (lihat SessionOptions.Budget). Pembuatan sesi
// sendiri tidak mereservasi budget; reservasi terjadi di setiap Infer.
func NewModelSessionWithOptions(model LoadedModel, opts SessionOptions) (*ModelSession, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: loaded model is required", errs.ErrInvalidArgument)
	}
	if opts.MaxBatch < 1 {
		return nil, fmt.Errorf("%w: maxBatch must be positive, got %d", errs.ErrInvalidArgument, opts.MaxBatch)
	}
	if opts.RequestBytes < 0 {
		return nil, fmt.Errorf("%w: session request bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if opts.RequestBytes > 0 && opts.Budget == nil {
		return nil, fmt.Errorf("%w: session request bytes requires a memory budget", errs.ErrInvalidArgument)
	}
	tracked, _ := model.(SessionTrackedModel)
	if tracked != nil {
		if err := tracked.AcquireSession(); err != nil {
			return nil, err
		}
	}
	return &ModelSession{
		status:       SessionStatusNew,
		model:        model,
		maxBatch:     opts.MaxBatch,
		sem:          make(chan struct{}, opts.MaxBatch),
		stopping:     make(chan struct{}),
		done:         make(chan struct{}),
		budget:       opts.Budget,
		requestBytes: opts.RequestBytes,
	}, nil
}

// Descriptor mengembalikan deskriptor model yang terikat pada sesi.
func (s *ModelSession) Descriptor() *ModelDescriptor {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Descriptor()
}

// Manifest mengembalikan manifest model yang terikat pada sesi.
func (s *ModelSession) Manifest() *ModelManifest {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Manifest()
}

// Tokenizer mengembalikan tokenizer yang terikat pada model sesi, atau nil
// bila model tidak menyertakan tokenizer.
func (s *ModelSession) Tokenizer() data.Tokenizer {
	if s == nil || s.model == nil {
		return nil
	}
	return s.model.Tokenizer()
}

// Start memulai pekerja sesi dan mengubah status ke Running.
func (s *ModelSession) Start(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: session already started or closed, current state %s", errs.ErrInvalidState, s.status)
	}
	s.status = SessionStatusRunning
	s.ctx, s.cancel = context.WithCancel(ctx)
	return nil
}

// Stop menghentikan penerimaan permintaan baru tetapi menyelesaikan yang
// sedang berjalan. Mengubah status ke Stopped.
func (s *ModelSession) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		status := s.status
		s.mu.Unlock()
		return fmt.Errorf("%w: session is not running, current state %s", errs.ErrInvalidState, status)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	s.mu.Unlock()
	s.inflight.Wait()
	return nil
}

// Close menutup sesi, membatalkan permintaan yang sedang berjalan, dan
// menunggu semua pekerja berhenti. Idempotent.
func (s *ModelSession) Close() error {
	s.mu.Lock()
	if s.status == SessionStatusClosed {
		s.mu.Unlock()
		<-s.done
		return nil
	}
	s.status = SessionStatusClosed
	s.mu.Unlock()

	if s.cancel != nil {
		s.cancel()
	}
	select {
	case <-s.stopping:
	default:
		close(s.stopping)
	}
	s.inflight.Wait()
	if tracked, ok := s.model.(SessionTrackedModel); ok {
		// Lepas referensi sesi dan pangkas cache idle yang tidak lagi
		// dipakai sesi. Tidak menutup entry aktif. ReleaseSession
		// harus selesai sebelum done ditutup: Close konkuren kedua
		// menunggu done dan tidak boleh kembali (lalu meng-unload
		// model) selagi referensi sesi ini masih terpegang.
		tracked.TrimIdleCache()
		_ = tracked.ReleaseSession()
	}
	close(s.done)
	return nil
}

func (s *ModelSession) recordSessionRejected() {
	s.mu.Lock()
	s.stats.RequestsRejected++
	s.mu.Unlock()
}

func (s *ModelSession) recordSessionDone(success bool) {
	s.mu.Lock()
	s.stats.ActiveRequests--
	if success {
		s.stats.RequestsCompleted++
	} else {
		s.stats.RequestsFailed++
	}
	s.mu.Unlock()
}

// Infer menjalankan satu permintaan inferensi melalui sesi. Admission
// dibatasi semaphore berkapasitas MaxBatch; panggilan yang diterima
// dicatat di inflight sehingga Stop/Close menunggu panggilan yang sedang
// berjalan selesai sebelum kembali (Close juga membatalkan s.ctx).
func (s *ModelSession) Infer(ctx context.Context, input any) (out any, err error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.RLock()
	if s.status != SessionStatusRunning || s.infer == nil {
		status := s.status
		s.mu.RUnlock()
		s.recordSessionRejected()
		return nil, fmt.Errorf("%w: session is not ready for inference, current state %s", errs.ErrInvalidState, status)
	}
	infer := s.infer
	budget := s.budget
	requestBytes := s.requestBytes
	// Add di bawah RLock: Stop/Close mengubah status di bawah Lock
	// sebelum Wait, sehingga tidak ada Add konkuren dengan Wait.
	s.inflight.Add(1)
	s.mu.RUnlock()
	defer s.inflight.Done()

	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	case <-ctx.Done():
		s.recordSessionRejected()
		return nil, ctx.Err()
	case <-s.stopping:
		s.recordSessionRejected()
		return nil, fmt.Errorf("%w: session is stopping", errs.ErrInvalidState)
	}

	s.mu.Lock()
	s.stats.RequestsSubmitted++
	s.stats.ActiveRequests++
	s.mu.Unlock()
	defer func() { s.recordSessionDone(err == nil) }()

	if budget != nil && requestBytes > 0 {
		// Admission control per-request: reservasi sebelum inferensi
		// jalan, dilepas setelah selesai (termasuk saat infer gagal).
		res, resErr := budget.Reserve(ctx, memory.MemoryRequestStage, requestBytes)
		if resErr != nil {
			return nil, resErr
		}
		if !res.Satisfied() {
			// Grant sebagian (policy bounded) tidak cukup untuk satu
			// request penuh; lepas kembali dan tolak secara eksplisit.
			granted, requested := res.Bytes(), res.Requested()
			_ = res.Release()
			return nil, fmt.Errorf("%w: request staging grant %d of %d bytes", memory.ErrMemoryLimit, granted, requested)
		}
		out, err = infer(ctx, input)
		_ = res.Release()
		return out, err
	}
	out, err = infer(ctx, input)
	return out, err
}

// SetInferFunc menyetel fungsi inferensi inti untuk sesi. Hanya dapat
// dipanggil sebelum Start.
func (s *ModelSession) SetInferFunc(fn func(ctx context.Context, input any) (any, error)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: cannot set infer function after session has started, current state %s", errs.ErrInvalidState, s.status)
	}
	if fn == nil {
		return fmt.Errorf("%w: infer function is required", errs.ErrInvalidArgument)
	}
	s.infer = fn
	return nil
}

// Status mengembalikan status siklus hidup sesi saat ini.
func (s *ModelSession) Status() SessionStatus {
	if s == nil {
		return SessionStatusNew
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.status
}

// Stats mengembalikan salinan statistik sesi.
func (s *ModelSession) Stats() SessionStats {
	if s == nil {
		return SessionStats{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stats
}

// MaterializationPolicy mengontrol kapan bobot dimaterialisasi.
type MaterializationPolicy string

const (
	// MaterializeEager mematerialisasi bobot saat load (default).
	MaterializeEager MaterializationPolicy = "eager"
	// MaterializeLazy mematerialisasi bobot per tensor saat dibutuhkan loader.
	MaterializeLazy MaterializationPolicy = "lazy"
)

// PrefetchPolicy mengontrol prefetch opsional untuk materialisasi lazy.
type PrefetchPolicy string

const (
	// PrefetchNone tidak melakukan prefetch.
	PrefetchNone PrefetchPolicy = "none"
	// PrefetchSequential memberi hint prefetch berurutan.
	PrefetchSequential PrefetchPolicy = "sequential"
)

// LoadOptions mengontrol pemuatan artefak model.
type LoadOptions struct {
	// DescriptorID memilih deskriptor arsitektur; kosong berarti deduksi
	// dari metadata artefak.
	DescriptorID string `json:"descriptor_id,omitempty"`
	// TokenizerAlgorithm memaksa algoritme tokenizer; kosong berarti ikut
	// deskriptor.
	TokenizerAlgorithm string `json:"tokenizer_algorithm,omitempty"`
	// DType adalah dtype komputasi target; Invalid berarti ikut deskriptor.
	DType string `json:"dtype,omitempty"`
	// MaxContext menimpa batas konteks dari deskriptor bila positif.
	MaxContext int64 `json:"max_context,omitempty"`
	// StrictWeights bila true menolak bobot yang tidak cocok atau hilang
	// alih-alih memperingatkan.
	StrictWeights bool `json:"strict_weights,omitempty"`
	// Materialization mengontrol eager/lazy materialization bobot.
	Materialization MaterializationPolicy `json:"materialization,omitempty"`
	// Prefetch mengontrol hint prefetch untuk lazy materialization.
	Prefetch PrefetchPolicy `json:"prefetch,omitempty"`
	// PackedWeights, bila true, mengikat proyeksi rank-2 terkuantisasi
	// (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q6_K) sebagai PackedLinear packed GGML
	// alih-alih materialisasi dense F32: load tidak mendekuanti tensor
	// tersebut dan decode membaca packed bytes langsung. Embedding,
	// norma, dan bias tetap dense. Hanya untuk materialisasi eager;
	// kombinasi dengan MaterializeLazy ditolak eksplisit. Default false
	// berarti jalur dense yang lama persis.
	PackedWeights bool `json:"packed_weights,omitempty"`
	// DirectWeights, bila true, mengikat proyeksi float (F32/F16) sebagai
	// DirectLinear yang mengeksekusi matmul lewat compute.Registry
	// langsung di atas tensor bobot. Memerlukan materialisasi eager.
	DirectWeights bool `json:"direct_weights,omitempty"`
	// ComputeRegistry adalah registry untuk DirectWeights; nil berarti
	// registry CPU default yang dibuat loader dan dimiliki LoadedModel
	// (ditutup saat model ditutup). Registry dari pemanggil tidak
	// pernah ditutup loader.
	ComputeRegistry *compute.Registry `json:"-"`
	// Budget, bila diisi, dipakai untuk admission control saat load:
	// mapped virtual bytes sebesar ukuran file dan estimasi byte heap
	// materialisasi direservasi sebelum bobot dimuat, dan dilepas saat
	// LoadedModel ditutup. Kegagalan reservasi menggagalkan load.
	Budget *memory.Budget `json:"-"`
	// Tracer, bila diisi, merekam span model.load untuk pemuatan.
	Tracer *observability.Tracer `json:"-"`
}
