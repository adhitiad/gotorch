package gateway

import (
	"context"
	"net/http"
	"time"
)

// ListenAndServe melayani sampai Shutdown dipanggil atau listener gagal.
// Server yang dibuat memakai timeout header/idle terbatas; TLS adalah
// tanggung jawab listener aplikasi (atau deployment loopback lokal).
func (s *Server) ListenAndServe(addr string) error {
	srv := &http.Server{
		Addr:              addr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	s.httpMu.Lock()
	s.httpSrv = srv
	s.httpMu.Unlock()
	return srv.ListenAndServe()
}

// Shutdown melakukan graceful shutdown server HTTP yang berjalan (bila
// ada) lalu menghentikan router terpasang (bila ada) dengan context yang
// sama.
func (s *Server) Shutdown(ctx context.Context) error {
	s.draining.Store(true)
	s.httpMu.Lock()
	srv := s.httpSrv
	s.httpMu.Unlock()
	var err error
	if srv != nil {
		err = srv.Shutdown(ctx)
	}
	if router := s.router.Load(); router != nil {
		if stopErr := router.Stop(ctx); err == nil {
			err = stopErr
		}
	}
	return err
}

// Stats adalah counter request server untuk diagnostics.
type Stats struct {
	Started   int64 `json:"started"`
	Completed int64 `json:"completed"`
	Failed    int64 `json:"failed"`
	Active    int64 `json:"active"`
}

// Stats mengembalikan snapshot counter request saat ini.
func (s *Server) Stats() Stats {
	return Stats{
		Started:   s.started.Load(),
		Completed: s.completed.Load(),
		Failed:    s.failed.Load(),
		Active:    s.active.Load(),
	}
}
