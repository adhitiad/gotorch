package compiler

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// Session adalah sesi kompilasi/eksekusi terkelola yang mengintegrasikan
// lifecycle compile -> execute -> cancel -> close dengan kontrak komponen
// runtime (Name/Start/Stop). Session memenuhi interface runtime.Component
// secara struktural, sehingga dapat langsung dipasang ke runtime.Manager
// tanpa import cycle; Stop menutup sesi dan registry milik sesi.
//
// Sebuah Session aman dipakai konkuren untuk Compile/Run; setiap Run
// membuat executor dan engine sendiri di atas registry sesi.
// Nilai nol tidak valid; gunakan NewSession. Session tidak boleh disalin
// setelah penggunaan pertama.
type Session struct {
	cfg SessionConfig

	mu            sync.RWMutex
	state         sessionState
	registry      *compute.Registry
	ownedRegistry bool
	// slotPool adalah pool template slot reuse antar-run milik sesi;
	// dibuat di Start, ditutup di Stop setelah operasi aktif terkuras.
	slotPool *slotTemplatePool
	// active melacak Compile/Run yang sedang berjalan agar Stop dapat
	// menguras pekerjaan yang sudah mulai sebelum registry ditutup.
	active sync.WaitGroup

	plansCompiled int64
	cacheHits     int64
	failedRuns    int64
	totalRuns     int64
	compileLast   time.Duration
	compileTotal  time.Duration
	runDurations  []time.Duration
	lastMetrics   ExecutionMetrics
}

type sessionState uint8

const (
	sessionNew sessionState = iota
	sessionRunning
	sessionClosed
)

func (s sessionState) String() string {
	switch s {
	case sessionRunning:
		return "running"
	case sessionClosed:
		return "closed"
	default:
		return "new"
	}
}

// SessionConfig mengonfigurasi Session. Nilai nol berarti default:
// selector default, satu worker, eksekusi serial, tanpa compile cache,
// registry CPU default yang dibuat dan ditutup oleh sesi.
type SessionConfig struct {
	// Name adalah nama komponen untuk integrasi runtime.Manager.
	// Kosong berarti "compiler".
	Name string
	// Selector memilih backend per step. Nil berarti default.
	Selector *KernelSelector
	// MaxWorkers adalah batas worker plan dan eksekusi paralel.
	// Nilai di bawah 1 dinormalisasi menjadi 1.
	MaxWorkers int
	// Parallel memilih ExecutionEngine.RunParallel (wave-based) alih-alih
	// Run serial. Executor CPU aman konkuren setelah konstanta dimuat.
	Parallel bool
	// Cache adalah compile cache semantik opsional untuk Compile.
	Cache *CompileCache
	// CacheOptions dipakai bersama Put/Get cache oleh sesi.
	CacheOptions CompileCacheOptions
	// Registry adalah registry eksekusi. Bila nil, sesi membuat registry
	// CPU default dan menutupnya saat Stop. Registry yang diberikan
	// pemanggil tidak pernah ditutup oleh sesi.
	Registry *compute.Registry
	// WarmupRuns adalah jumlah run pertama setelah run pertama (cold
	// start) yang diklasifikasikan sebagai warm-up dalam profil fase.
	// Nilai negatif dinormalisasi menjadi 0; default 0 berarti tidak ada
	// run warm-up khusus (steady-state dihitung dari run kedua).
	WarmupRuns int
	// SlotPoolMaxBytes membatasi total byte template storage slot reuse
	// yang ditahan pool bersama sesi antar-run. Nol berarti default
	// 256 MiB; negatif menonaktifkan pool bersama (template dibuat per
	// run oleh executor). Template di atas batas tidak ditahan — lease
	// jatuh ke alokasi segar, tidak pernah error.
	SlotPoolMaxBytes int64
}

// CompiledGraph adalah artefak hasil Session.Compile: plan ter-lowering,
// memory plan, penjelasan plan, dan waktu kompilasi yang terukur.
type CompiledGraph struct {
	Graph           *Graph
	Plan            *ExecutionPlan
	Memory          *MemoryPlan
	Explanation     PlanExplanation
	Fingerprint     string
	CompileDuration time.Duration
	CacheHit        bool
}

// ExplainJSON mengembalikan penjelasan plan sebagai JSON machine-readable.
// Isinya hanya metadata (op, backend, dependensi, workspace), tidak pernah
// nilai tensor, bobot, atau konstanta.
func (c *CompiledGraph) ExplainJSON() ([]byte, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil compiled graph", errs.ErrInvalidArgument)
	}
	return json.Marshal(c.Explanation)
}

// DefaultSessionConfig mengembalikan SessionConfig eksplisit yang setara
// dengan nilai nol: nama "compiler", satu worker, eksekusi serial, dan
// registry CPU default yang dibuat serta ditutup oleh sesi.
func DefaultSessionConfig() SessionConfig {
	return SessionConfig{Name: "compiler", MaxWorkers: 1}
}

// NewSession membuat sesi dalam keadaan baru. Panggil Start sebelum
// Compile/Run (runtime.Manager memanggil Start sebagai komponen).
func NewSession(cfg SessionConfig) *Session {
	if cfg.Name == "" {
		cfg.Name = "compiler"
	}
	if cfg.MaxWorkers < 1 {
		cfg.MaxWorkers = 1
	}
	if cfg.WarmupRuns < 0 {
		cfg.WarmupRuns = 0
	}
	if cfg.Selector == nil {
		cfg.Selector = NewKernelSelector(nil)
	}
	return &Session{cfg: cfg}
}

func (s *Session) name() string {
	if s == nil || s.cfg.Name == "" {
		return "compiler"
	}
	return s.cfg.Name
}

// Name mengembalikan nama komponen sesi.
func (s *Session) Name() string { return s.name() }

// State mengembalikan keadaan sesi sebagai string.
func (s *Session) State() string {
	if s == nil {
		return "closed"
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state.String()
}

// Start memulai sesi: membuat registry milik sesi bila pemanggil tidak
// menyediakannya. Start idempoten selama sesi berjalan.
func (s *Session) Start(ctx context.Context) error {
	if s == nil {
		return fmt.Errorf("%w: nil session", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch s.state {
	case sessionRunning:
		return nil
	case sessionClosed:
		return fmt.Errorf("%w: session %q is closed", errs.ErrInvalidState, s.name())
	}
	if s.cfg.Registry != nil {
		s.registry = s.cfg.Registry
		s.ownedRegistry = false
	} else {
		registry, err := compute.NewDefaultCPURegistry()
		if err != nil {
			return err
		}
		s.registry = registry
		s.ownedRegistry = true
	}
	if s.cfg.SlotPoolMaxBytes >= 0 && s.slotPool == nil {
		budget := s.cfg.SlotPoolMaxBytes
		if budget == 0 {
			budget = defaultSlotPoolBudgetBytes
		}
		s.slotPool = newSlotTemplatePool(budget)
	}
	s.state = sessionRunning
	return nil
}

// Stop menutup sesi dan registry milik sesi (bukan registry pemanggil).
// Stop idempoten dan memenuhi kontrak Stop runtime.Component.
func (s *Session) Stop(ctx context.Context) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if s.state == sessionClosed {
		s.mu.Unlock()
		return nil
	}
	s.state = sessionClosed
	owned := s.ownedRegistry && s.registry != nil
	registry := s.registry
	s.registry = nil
	s.ownedRegistry = false
	pool := s.slotPool
	s.slotPool = nil
	s.mu.Unlock()
	// Kuras Compile/Run yang sudah mulai sebelum registry ditutup agar
	// pekerjaan yang sedang berjalan tidak kehilangan backend-nya.
	s.active.Wait()
	if pool != nil {
		pool.close()
	}
	if owned {
		return registry.Close()
	}
	return nil
}

// Close menutup sesi tanpa konteks eksplisit. Runtime.Manager memakai Stop.
func (s *Session) Close() error {
	return s.Stop(context.Background())
}

// beginOp menandai satu operasi baru yang berjalan dan mengembalikan
// registry serta pool template slot sesi (bisa nil bila dinonaktifkan
// lewat konfigurasi). Pendaftarannya berada di bawah lock baca yang sama
// dengan pemeriksaan state, sehingga Stop (yang menulis state di bawah
// lock tulis lalu menguras active) tidak dapat melewatkan operasi yang
// sudah mulai — pool yang ditangkap di sini aman dipakai sampai operasi
// selesai karena Stop menutupnya hanya setelah drain.
func (s *Session) beginOp() (*compute.Registry, *slotTemplatePool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.state != sessionRunning {
		return nil, nil, fmt.Errorf("%w: session %q is %s, not running", errs.ErrInvalidState, s.name(), s.state.String())
	}
	s.active.Add(1)
	return s.registry, s.slotPool, nil
}

// Compile me-lowering graf (memakai compile cache semantik sesi bila ada)
// dan menyusun memory plan-nya. Durasi kompilasi dicatat ke profil sesi.
func (s *Session) Compile(ctx context.Context, g *Graph) (*CompiledGraph, error) {
	if s == nil || g == nil {
		return nil, fmt.Errorf("%w: session and graph are required", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	registry, _, err := s.beginOp()
	if err != nil {
		return nil, err
	}
	defer s.active.Done()

	start := time.Now()
	var plan *ExecutionPlan
	hit := false
	if s.cfg.Cache != nil {
		plan, hit, err = lowerGraphCached(g, s.cfg.Selector, s.cfg.MaxWorkers, s.cfg.Cache, registry, s.cfg.CacheOptions)
	} else {
		plan, err = LowerGraph(g, s.cfg.Selector, s.cfg.MaxWorkers)
	}
	if err != nil {
		return nil, err
	}
	memoryPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		return nil, fmt.Errorf("memory planning: %w", err)
	}
	duration := time.Since(start)
	fingerprint, _ := g.Fingerprint()

	s.mu.Lock()
	s.plansCompiled++
	if hit {
		s.cacheHits++
	}
	s.compileLast = duration
	s.compileTotal += duration
	s.mu.Unlock()

	return &CompiledGraph{
		Graph:           g,
		Plan:            plan,
		Memory:          memoryPlan,
		Explanation:     plan.Explain(),
		Fingerprint:     fingerprint,
		CompileDuration: duration,
		CacheHit:        hit,
	}, nil
}

func (s *Session) recordFailedRun() {
	s.mu.Lock()
	s.failedRuns++
	s.mu.Unlock()
}
