package inference

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// StepInferFunc menjalankan satu iteration untuk satu request aktif.
// step adalah nomor step 0-based; done=true menandakan request selesai dan
// output adalah hasil akhirnya. Implementasi harus menghormati ctx dan tidak
// menyimpan state antar request.
type StepInferFunc func(ctx context.Context, input any, step int) (done bool, output any, err error)

// EnableIterationSteps mengaktifkan eksekusi iteration-level di scheduler ini:
// satu iteration menjalankan tepat satu step untuk setiap request aktif, dan
// request baru hanya diadmit pada batas iteration dari FairQueue yang sudah
// ada. Tidak ada scheduler/server baru, dan batch grouping whole-request
// digantikan mode ini.
//
// Syarat: fn non-nil, Workers == 1 (satu driver iteration memegang himpunan
// aktif tanpa state bersama antar worker), dan continuous batching belum
// diaktifkan.
func (s *RequestScheduler) EnableIterationSteps(fn StepInferFunc) error {
	if fn == nil {
		return fmt.Errorf("%w: step infer function is required", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: iteration steps must be enabled before Start (status %s)", errs.ErrInvalidState, s.status)
	}
	if s.cfg.Workers != 1 {
		return fmt.Errorf("%w: iteration steps requires Workers == 1, got %d", errs.ErrInvalidArgument, s.cfg.Workers)
	}
	if s.batchCfg.Enabled {
		return fmt.Errorf("%w: iteration steps cannot be combined with continuous batching", errs.ErrInvalidArgument)
	}
	s.stepInfer = fn
	return nil
}

// activeStep adalah satu request aktif beserta jumlah step yang sudah dijalankan.
type activeStep struct {
	req  scheduledRequest
	step int
}

// iterationLoop adalah driver iteration-level: admission hanya di batas
// iteration, satu step per request aktif per iteration, dan penyelesaian
// request (sukses/gagal/cancel/deadline) diisolasi per request.
func (s *RequestScheduler) iterationLoop() {
	var active []activeStep
	for {
		s.mu.Lock()
		for {
			if s.status != SessionStatusRunning && s.fair.Len() == 0 && len(active) == 0 {
				s.mu.Unlock()
				return
			}
			admitted := false
			for s.fair.Len() > 0 {
				if s.admission.MaxActiveRequests > 0 && len(active) >= s.admission.MaxActiveRequests {
					break
				}
				req, dropped, ok := s.fair.PopWithDropped(time.Now())
				s.dropExpiredLocked(dropped)
				if !ok {
					break
				}
				if s.admission.MaxActiveTokens > 0 && s.adm.activeTokens+req.meta.Cost.TotalTokens > s.admission.MaxActiveTokens {
					// Kembalikan ke antrean: admission token penuh.
					if err := s.fair.Push(req, time.Now()); err != nil {
						s.finishRequest(req, &Result{ID: req.id, Err: err})
					}
					break
				}
				s.stats.ActiveRequests++
				s.adm.activeRequests++
				if s.classActive == nil {
					s.classActive = map[RequestClass]int{}
				}
				s.classActive[req.meta.Class]++
				s.adm.queuedTokens -= req.meta.Cost.TotalTokens
				if s.adm.queuedTokens < 0 {
					s.adm.queuedTokens = 0
				}
				s.adm.activeTokens += req.meta.Cost.TotalTokens
				active = append(active, activeStep{req: req})
				admitted = true
			}
			if admitted || len(active) > 0 {
				break
			}
			s.cond.Wait()
		}
		if s.status != SessionStatusRunning && len(active) > 0 {
			// Stop: selesaikan request aktif dengan error agar shutdown
			// berbatas (tidak menunggu step function yang tak pernah selesai).
			// finishRequest mengunci s.mu, jadi lepaskan lock dulu.
			stopping := active
			active = nil
			s.mu.Unlock()
			stopErr := fmt.Errorf("%w: scheduler stopping", errs.ErrInvalidState)
			for _, st := range stopping {
				s.finishRequest(st.req, &Result{ID: st.req.id, Err: stopErr})
			}
			continue
		}
		snapshot := append([]activeStep(nil), active...)
		s.mu.Unlock()

		// Satu iteration: tepat satu step untuk setiap request aktif.
		remaining := active[:0]
		for _, st := range snapshot {
			req := st.req
			if err := req.ctx.Err(); err != nil {
				s.finishRequest(req, &Result{ID: req.id, Err: err})
				continue
			}
			if !req.meta.Deadline.IsZero() && time.Now().After(req.meta.Deadline) {
				s.finishRequest(req, &Result{ID: req.id, Err: fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)})
				continue
			}
			done, out, err := s.stepInfer(req.ctx, req.input, st.step)
			if err != nil || done {
				s.finishRequest(req, &Result{ID: req.id, Data: out, Err: err})
				continue
			}
			st.step++
			remaining = append(remaining, st)
		}
		active = remaining
	}
}
