package distributed

import (
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// HeartbeatSupervisor adalah goroutine tunggal berkala yang menandai
// worker basi lewat WorkerManager.CheckStale. Kebijakan timeout bersumber
// dari ResourceLimits.HeartbeatTimeout milik manager (satu sumber
// kebenaran); supervisor hanya mengatur interval pemeriksaan. Supervisor
// tidak me-restart worker: recovery adalah tanggung jawab koordinator
// lewat checkpoint (misalnya LoadAllShards) atau registrasi ulang
// (rejoin WorkerManager.Register dengan identitas yang sama).
//
// Siklus hidupnya sekali pakai: Start sekali, lalu Stop. Start setelah
// Stop ditolak.
type HeartbeatSupervisor struct {
	manager  *WorkerManager
	interval time.Duration

	mu      sync.Mutex
	running bool
	stopped bool
	stopCh  chan struct{}
	doneCh  chan struct{}
}

// NewHeartbeatSupervisor membuat supervisor untuk manager dengan interval
// pemeriksaan positif.
func NewHeartbeatSupervisor(manager *WorkerManager, interval time.Duration) (*HeartbeatSupervisor, error) {
	if manager == nil {
		return nil, fmt.Errorf("%w: nil worker manager", errs.ErrInvalidArgument)
	}
	if interval <= 0 {
		return nil, fmt.Errorf("%w: heartbeat supervisor interval %v must be positive", errs.ErrInvalidArgument, interval)
	}
	return &HeartbeatSupervisor{manager: manager, interval: interval}, nil
}

// Start memulai goroutine pemeriksaan. Memanggil Start saat sudah berjalan
// atau setelah Stop mengembalikan errs.ErrInvalidState.
func (s *HeartbeatSupervisor) Start() error {
	if s == nil {
		return fmt.Errorf("%w: nil heartbeat supervisor", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stopped {
		return fmt.Errorf("%w: heartbeat supervisor already stopped", errs.ErrInvalidState)
	}
	if s.running {
		return fmt.Errorf("%w: heartbeat supervisor already running", errs.ErrInvalidState)
	}
	s.running = true
	s.stopCh = make(chan struct{})
	s.doneCh = make(chan struct{})
	go s.loop(s.stopCh, s.doneCh)
	return nil
}

func (s *HeartbeatSupervisor) loop(stopCh <-chan struct{}, doneCh chan<- struct{}) {
	defer close(doneCh)
	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()
	for {
		select {
		case <-stopCh:
			return
		case now := <-ticker.C:
			s.manager.CheckStale(now)
		}
	}
}

// Stop menghentikan goroutine dan menunggu ia keluar. Idempoten: Stop pada
// supervisor yang belum atau sudah berhenti langsung kembali.
func (s *HeartbeatSupervisor) Stop() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if !s.running {
		s.mu.Unlock()
		return
	}
	s.running = false
	s.stopped = true
	stopCh := s.stopCh
	doneCh := s.doneCh
	s.mu.Unlock()
	close(stopCh)
	<-doneCh
}

// Running melaporkan apakah goroutine supervisor sedang berjalan.
func (s *HeartbeatSupervisor) Running() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.running
}
